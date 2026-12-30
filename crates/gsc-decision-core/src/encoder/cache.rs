//! 16 分片 LRU 特征缓存（REQ-ENC-CACHE-3、REQ-PERF-CONCURRENCY-2、DF-FEATURE-CACHE）。
//!
//! 键为 prompt 字符串；命中 `move_to_end`；未命中 prompt 按首次出现顺序去重后一次编码，
//! 编码期间不持有任何分片锁；结果按输入原始顺序（含重复 prompt）回填。

use std::collections::{HashMap, HashSet};
use std::hash::{Hash, Hasher};
use std::num::NonZeroUsize;

use lru::LruCache;
use parking_lot::RwLock;

use crate::error::{ErrorCode, GscDecisionError};

/// 默认特征缓存分片数。
pub const DEFAULT_SHARD_COUNT: usize = 16;

struct Shard {
    capacity: usize,
    cache: RwLock<LruCache<String, Vec<f32>>>,
}

impl std::fmt::Debug for Shard {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("Shard")
            .field("capacity", &self.capacity)
            .field("len", &self.cache.read().len())
            .finish()
    }
}

/// 分片 LRU 特征缓存；`capacity == 0` 表示关闭缓存（get 恒 None、put 不存）。
pub struct ShardedFeatureCache {
    capacity: usize,
    shards: Vec<Shard>,
}

impl std::fmt::Debug for ShardedFeatureCache {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("ShardedFeatureCache")
            .field("capacity", &self.capacity)
            .field("shard_count", &self.shards.len())
            .field("len", &self.len())
            .finish()
    }
}

impl ShardedFeatureCache {
    /// 创建总容量 `capacity`、默认 16 分片的缓存；容量 0 关闭。
    pub fn new(capacity: usize) -> Self {
        Self::build(capacity, DEFAULT_SHARD_COUNT)
    }

    /// 指定分片数构造；`shards == 0` 返回 `RequestInvalid`。
    /// 容量按分片均分、余数分给前几片，各分片容量之和恒等于 `capacity`。
    pub fn with_shards(capacity: usize, shards: usize) -> Result<Self, GscDecisionError> {
        if shards == 0 {
            return Err(GscDecisionError::new(
                ErrorCode::RequestInvalid,
                "feature cache shard count must be >= 1",
            ));
        }
        Ok(Self::build(capacity, shards))
    }

    fn build(capacity: usize, shard_count: usize) -> Self {
        let base = capacity / shard_count;
        let remainder = capacity % shard_count;
        let shards = (0..shard_count)
            .map(|index| {
                let per_shard = base + usize::from(index < remainder);
                // capacity == 0 的分片从不写入，LruCache 底层容量至少为 1 即可。
                let alloc_capacity =
                    NonZeroUsize::new(per_shard.max(1)).expect("per_shard.max(1) is always >= 1");
                Shard {
                    capacity: per_shard,
                    cache: RwLock::new(LruCache::new(alloc_capacity)),
                }
            })
            .collect();
        Self { capacity, shards }
    }

    fn shard_index(&self, key: &str) -> usize {
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        key.hash(&mut hasher);
        (hasher.finish() % self.shards.len() as u64) as usize
    }

    /// 查询缓存；命中会 move_to_end（短写锁）。
    pub fn get(&self, key: &str) -> Option<Vec<f32>> {
        let shard = &self.shards[self.shard_index(key)];
        if shard.capacity == 0 {
            return None;
        }
        shard.cache.write().get(key).cloned()
    }

    /// 写入缓存；容量 0 的分片或整体容量 0 直接忽略；超容量由 LRU 自动淘汰。
    pub fn put(&self, key: String, value: Vec<f32>) {
        if self.capacity == 0 {
            return;
        }
        let shard = &self.shards[self.shard_index(&key)];
        if shard.capacity == 0 {
            return;
        }
        shard.cache.write().put(key, value);
    }

    /// 先查缓存，未命中 prompt 去重（保持首次出现顺序）后调用 `encode_fn` 一次，
    /// 写回缓存并按原始输入顺序回填全部位置（包括重复 prompt）。
    pub fn get_or_encode<F>(
        &self,
        prompts: &[String],
        encode_fn: F,
    ) -> Result<Vec<Vec<f32>>, GscDecisionError>
    where
        F: FnOnce(&[String]) -> Result<Vec<Vec<f32>>, GscDecisionError>,
    {
        if prompts.is_empty() {
            return Ok(Vec::new());
        }

        let mut results: Vec<Option<Vec<f32>>> = vec![None; prompts.len()];
        let mut seen_missing: HashSet<&str> = HashSet::new();
        let mut missing: Vec<String> = Vec::new();
        for (index, prompt) in prompts.iter().enumerate() {
            if let Some(hit) = self.get(prompt) {
                results[index] = Some(hit);
            } else if seen_missing.insert(prompt.as_str()) {
                missing.push(prompt.clone());
            }
        }

        if !missing.is_empty() {
            let encoded = encode_fn(&missing)?;
            if encoded.len() != missing.len() {
                return Err(GscDecisionError::new(
                    ErrorCode::Internal,
                    format!(
                        "encoder returned {} rows for {} prompts",
                        encoded.len(),
                        missing.len()
                    ),
                ));
            }
            let width = encoded.first().map_or(0, Vec::len);
            if encoded.iter().any(|row| row.len() != width) {
                return Err(GscDecisionError::new(
                    ErrorCode::Internal,
                    "encoder returned inconsistent feature dimensions across rows",
                ));
            }

            for (prompt, row) in missing.iter().zip(encoded.iter()) {
                self.put(prompt.clone(), row.clone());
            }

            let missing_index: HashMap<&str, usize> = missing
                .iter()
                .enumerate()
                .map(|(index, prompt)| (prompt.as_str(), index))
                .collect();
            for (index, prompt) in prompts.iter().enumerate() {
                if results[index].is_none() {
                    let encoded_index =
                        missing_index.get(prompt.as_str()).copied().ok_or_else(|| {
                            GscDecisionError::new(
                                ErrorCode::Internal,
                                "missing prompt absent from encoded dedup table",
                            )
                        })?;
                    results[index] = Some(encoded[encoded_index].clone());
                }
            }
        }

        results
            .into_iter()
            .map(|row| {
                row.ok_or_else(|| {
                    GscDecisionError::new(
                        ErrorCode::Internal,
                        "missing feature row after cache lookup/encode",
                    )
                })
            })
            .collect()
    }

    /// 当前缓存条目总数。
    pub fn len(&self) -> usize {
        self.shards.iter().map(|s| s.cache.read().len()).sum()
    }

    /// 缓存是否为空。
    pub fn is_empty(&self) -> bool {
        self.shards.iter().all(|s| s.cache.read().is_empty())
    }

    /// 总容量上限。
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// 清空所有分片。
    pub fn clear(&self) {
        for shard in &self.shards {
            shard.cache.write().clear();
        }
    }

    /// 分片数量。
    pub fn shard_count(&self) -> usize {
        self.shards.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;

    fn prompt_vec(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| (*s).to_string()).collect()
    }

    #[test]
    fn zero_capacity_disables_cache() {
        let cache = ShardedFeatureCache::new(0);
        assert_eq!(cache.capacity(), 0);
        assert_eq!(cache.shard_count(), DEFAULT_SHARD_COUNT);
        cache.put("a".to_string(), vec![1.0]);
        assert_eq!(cache.get("a"), None);
        assert_eq!(cache.len(), 0);
        assert!(cache.is_empty());

        let calls = AtomicUsize::new(0);
        let prompts = prompt_vec(&["a", "a"]);
        let rows = cache
            .get_or_encode(&prompts, |missing| {
                assert_eq!(missing, &prompt_vec(&["a"]));
                calls.fetch_add(1, Ordering::SeqCst);
                Ok(missing.iter().map(|_| vec![1.0, 2.0]).collect())
            })
            .expect("encode ok");
        assert_eq!(rows.len(), 2);
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        let _ = cache.get_or_encode(&prompts, |missing| {
            calls.fetch_add(1, Ordering::SeqCst);
            Ok(missing.iter().map(|_| vec![1.0, 2.0]).collect())
        });
        assert_eq!(
            calls.load(Ordering::SeqCst),
            2,
            "capacity=0 must never hit cache"
        );
        assert_eq!(cache.len(), 0);
    }

    #[test]
    fn lru_eviction_and_move_to_end() {
        let cache = ShardedFeatureCache::with_shards(4, 1).expect("1 shard ok");
        for (k, v) in [("a", 1.0), ("b", 2.0), ("c", 3.0), ("d", 4.0)] {
            cache.put(k.to_string(), vec![v]);
        }
        assert_eq!(cache.len(), 4);
        assert_eq!(cache.get("a"), Some(vec![1.0]));
        // a 被 move_to_end，最久未用的是 b
        cache.put("e".to_string(), vec![5.0]);
        assert_eq!(cache.get("b"), None);
        assert_eq!(cache.get("a"), Some(vec![1.0]));
        assert_eq!(cache.get("e"), Some(vec![5.0]));
        assert_eq!(cache.len(), 4);
    }

    #[test]
    fn with_shards_validates_and_splits_capacity() {
        assert_eq!(
            ShardedFeatureCache::with_shards(16, 0).unwrap_err().code,
            ErrorCode::RequestInvalid
        );
        let cache = ShardedFeatureCache::with_shards(35, 16).expect("valid shards");
        assert_eq!(cache.capacity(), 35);
        assert_eq!(cache.shard_count(), 16);
        for i in 0..200 {
            cache.put(format!("key-{i}"), vec![i as f32]);
        }
        assert!(
            cache.len() <= 35,
            "len {} exceeded capacity 35",
            cache.len()
        );
        cache.clear();
        assert!(cache.is_empty());
        assert_eq!(cache.len(), 0);
    }

    #[test]
    fn cache_hit_does_not_invoke_encode() {
        let cache = ShardedFeatureCache::new(16);
        let calls = AtomicUsize::new(0);
        let prompts = prompt_vec(&["x", "y"]);
        cache
            .get_or_encode(&prompts, |missing| {
                calls.fetch_add(1, Ordering::SeqCst);
                Ok(missing.iter().map(|m| vec![m.len() as f32]).collect())
            })
            .expect("first encode");
        let cached = cache
            .get_or_encode(&prompts, |_missing| {
                calls.fetch_add(1, Ordering::SeqCst);
                Err(GscDecisionError::new(
                    ErrorCode::Internal,
                    "must not be called",
                ))
            })
            .expect("cache hit path");
        assert_eq!(cached, vec![vec![1.0], vec![1.0]]);
        assert_eq!(calls.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn duplicate_prompts_dedup_first_order_and_refill_in_order() {
        let cache = ShardedFeatureCache::new(16);
        let prompts = prompt_vec(&["b", "a", "b", "c", "a", "d"]);
        let seen = std::sync::Mutex::new(Vec::new());
        let rows = cache
            .get_or_encode(&prompts, |missing| {
                *seen.lock().unwrap() = missing.to_vec();
                Ok(missing
                    .iter()
                    .map(|m| vec![m.as_bytes()[0] as f32])
                    .collect())
            })
            .expect("encode ok");
        assert_eq!(
            seen.lock().unwrap().as_slice(),
            &prompt_vec(&["b", "a", "c", "d"])
        );
        assert_eq!(
            rows,
            vec![
                vec![b'b' as f32],
                vec![b'a' as f32],
                vec![b'b' as f32],
                vec![b'c' as f32],
                vec![b'a' as f32],
                vec![b'd' as f32]
            ]
        );
        assert_eq!(
            cache
                .get_or_encode(&[], |m| Ok(vec![vec![1.0]; m.len()]))
                .unwrap(),
            Vec::<Vec<f32>>::new()
        );
    }

    #[test]
    fn row_count_mismatch_and_dim_mismatch_return_internal() {
        let cache = ShardedFeatureCache::new(16);
        let prompts = prompt_vec(&["a", "b"]);
        let err = cache
            .get_or_encode(&prompts, |_m| Ok(vec![vec![1.0]]))
            .unwrap_err();
        assert_eq!(err.code, ErrorCode::Internal);
        assert_eq!(err.message, "encoder returned 1 rows for 2 prompts");

        let dim_err = cache
            .get_or_encode(&prompts, |_m| Ok(vec![vec![1.0], vec![1.0, 2.0]]))
            .unwrap_err();
        assert_eq!(dim_err.code, ErrorCode::Internal);
        assert_eq!(
            cache.len(),
            0,
            "failed batch must not partially populate cache"
        );
    }

    #[test]
    fn concurrent_read_write_never_exceeds_capacity() {
        let cache = Arc::new(ShardedFeatureCache::new(64));
        let handles: Vec<_> = (0..16)
            .map(|t| {
                let cache = Arc::clone(&cache);
                std::thread::spawn(move || {
                    for i in 0..200 {
                        let key = format!("k-{}", (t * 7 + i) % 128);
                        if let Some(v) = cache.get(&key) {
                            assert_eq!(v, vec![1.0]);
                        } else {
                            cache.put(key, vec![1.0]);
                        }
                    }
                })
            })
            .collect();
        for handle in handles {
            handle.join().expect("worker thread did not panic");
        }
        assert!(cache.len() <= cache.capacity());
    }
}
