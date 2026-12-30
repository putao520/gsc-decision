//! 外部多后端矩阵消费方共享辅助函数（供集成测试与单元测试复用）。

/// 六个编码器后端的规范名称（字典序）。
pub fn expected_backend_names() -> [&'static str; 6] {
    ["cpu", "cuda", "hash", "hip", "intel", "mlx"]
}

/// 构造一个指向 `/tmp` 下不存在模型目录的 `model_id`（不创建目录、不触发网络）。
pub fn nonexistent_model_id(tag: &str) -> String {
    assert!(!tag.trim().is_empty(), "tag must not be empty");
    format!(
        "/tmp/gsc-backend-matrix-missing-{tag}-{}",
        std::process::id()
    )
}

/// 从 Cargo.lock 文本提取全部 `name = "..."` 包名（逐行精确解析，不用正则）。
pub fn lock_package_names(lock_text: &str) -> Vec<String> {
    lock_text
        .lines()
        .filter_map(|line| {
            let value = line.trim().strip_prefix("name = ")?;
            let quoted = value.strip_prefix('"')?;
            quoted.strip_suffix('"').map(str::to_string)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn expected_names_are_sorted_six_backends() {
        let names = expected_backend_names();
        assert_eq!(names, ["cpu", "cuda", "hash", "hip", "intel", "mlx"]);
    }

    #[test]
    fn missing_model_id_is_tmp_absolute_path() {
        let id = nonexistent_model_id("unit");
        assert!(id.starts_with("/tmp/gsc-backend-matrix-missing-unit-"));
        assert!(!std::path::Path::new(&id).exists());
    }

    #[test]
    fn lock_parser_reads_only_exact_name_entries() {
        let sample = "[[package]]\nname = \"alpha\"\nversion = \"1.0.0\"\n\n[[package]]\nname = \"wgpu-types\"\n";
        assert_eq!(
            lock_package_names(sample),
            vec!["alpha".to_string(), "wgpu-types".to_string()]
        );
    }
}
