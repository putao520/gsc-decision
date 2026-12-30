//! TEST-LIB-EMBED-1：外部 crate 链接 `gsc-decision-core`（默认 features）内嵌调用验证。
//! 契约锚：REQ-LIB-EMBED-1、REQ-LIB-ERR-1、REQ-RUNTIME-LIFE-1、REQ-ENC-BACKENDS-4。

use std::sync::Arc;
use std::task::{Context, Poll, Wake, Waker};

use gsc_decision_core::config::{DecisionConfig, EncoderBackendChoice};
use gsc_decision_core::error::ErrorCode;
use gsc_decision_core::backend::MediaInput;
use gsc_decision_core::question::QuestionSpec;
use gsc_decision_core::schema::{is_compatible, DecisionResult, SCHEMA_VERSION};
use gsc_decision_core::service::{AsyncDecisionEngine, DecisionEngine};
use indexmap::IndexMap;
use serde_json::Value;

fn questions() -> IndexMap<String, QuestionSpec> {
    let mut map = IndexMap::new();
    map.insert(
        "positive".to_string(),
        QuestionSpec::Noul {
            instructions: "Is the statement positive?".to_string(),
            criteria: Some(["yes".to_string(), "no".to_string()]),
        },
    );
    map.insert(
        "kind".to_string(),
        QuestionSpec::Choice {
            instructions: "Which topic?".to_string(),
            options: vec!["tech".to_string(), "sports".to_string(), "finance".to_string()],
            criteria: None,
        },
    );
    map.insert(
        "urgency".to_string(),
        QuestionSpec::Score {
            instructions: "How urgent?".to_string(),
            levels: vec!["low".to_string(), "medium".to_string(), "high".to_string()],
            criteria: None,
        },
    );
    map
}

fn make_config(dir: &std::path::Path, seed: u64, cache_size: usize) -> DecisionConfig {
    let mut config = DecisionConfig::default();
    config.checkpoint_dir = dir.to_string_lossy().into_owned();
    config.encoder_backend = EncoderBackendChoice::Hash;
    config.feature_dim = 64;
    config.seed = seed;
    config.cache_size = cache_size;
    config.warmup = false;
    config.backend = "local".to_string();
    config.device_cache = None;
    config
}

/// 单线程立即就绪 future 执行器（不引入 tokio / 任何异步运行时 crate）。
fn block_on_ready<F: std::future::Future>(future: F) -> F::Output {
    struct NoopWake;
    impl Wake for NoopWake {
        fn wake(self: Arc<Self>) {}
    }
    let waker = Waker::from(Arc::new(NoopWake));
    let mut cx = Context::from_waker(&waker);
    let mut pinned = Box::pin(future);
    for _ in 0..1024 {
        match pinned.as_mut().poll(&mut cx) {
            Poll::Ready(value) => return value,
            Poll::Pending => std::thread::yield_now(),
        }
    }
    panic!("library future must complete without an external runtime");
}

#[test]
fn external_crate_decide_decide_many_feedback_info_readiness() {
    assert_eq!(SCHEMA_VERSION, "1");
    assert!(is_compatible("1", Some("1.2")));
    assert!(is_compatible("1.0", Some("1.2")));
    assert!(is_compatible("1.0", None));
    assert!(!is_compatible("1.0", Some("2.0")));

    let tmp = tempfile::tempdir().expect("tempdir");
    let config = make_config(tmp.path(), 7, 64);
    let engine = DecisionEngine::new(config).expect("engine builds without runtime or HTTP server");
    assert_eq!(engine.readiness()["ready"], Value::Bool(true));

    let qs = questions();
    let single = engine
        .decide("Product is great and reliable", &qs, &MediaInput::default(), None)
        .expect("decide");
    assert_eq!(single.decisions.len(), 3);
    for (name, result) in &single.decisions {
        let value = serde_json::to_value(result).expect("result serializes");
        assert!(value.get("schema_version").is_none());
        match result {
            DecisionResult::Noul(n) => {
                assert!((0.0..=1.0).contains(&n.noul));
                assert_eq!(value["type"], Value::String("noul".to_string()));
            }
            DecisionResult::Choice(c) => {
                assert!(options_contains(&qs[name], &c.choice));
                assert_eq!(value["type"], Value::String("choice".to_string()));
            }
            DecisionResult::Score(s) => {
                assert!((0.0..=2.0).contains(&s.score));
                assert_eq!(value["type"], Value::String("score".to_string()));
            }
        }
    }

    let states = vec![
        "Product is great".to_string(),
        "delivery was slow".to_string(),
        "Product is great".to_string(),
    ];
    let batch = engine.decide_many(&states, &qs, None).expect("decide_many");
    assert_eq!(batch.len(), 3);
    assert_eq!(batch[0].decisions, batch[2].decisions);

    let info = engine.info();
    assert!(info.get("service").is_some());
    let catalog = engine.catalog();
    assert_eq!(catalog.len(), 0); // 空目录下无 checkpoint 预加载

    // 空反馈列表是合法的幂等空操作，返回 accepted=0。
    let feedback = engine.feedback(&[]).expect("empty feedback ok");
    assert_eq!(feedback["accepted"], Value::from(0u64));

    let readiness = block_on_ready(AsyncDecisionEngine::new(Arc::new(
        DecisionEngine::new(make_config(tmp.path(), 7, 64)).expect("second engine"),
    )).readiness());
    assert_eq!(readiness["ready"], Value::Bool(true));

    engine.shutdown();
    engine.shutdown(); // 幂等
    let err = engine
        .decide("after shutdown", &qs, &MediaInput::default(), None)
        .expect_err("shutdown engine must reject decide");
    assert_eq!(err.code, ErrorCode::EngineShutdown);
    assert!(!err.message.is_empty());
}

#[test]
fn two_instances_are_isolated_and_async_engine_has_no_runtime_dependency() {
    let tmp_a = tempfile::tempdir().expect("tempdir a");
    let tmp_b = tempfile::tempdir().expect("tempdir b");
    let a = Arc::new(DecisionEngine::new(make_config(tmp_a.path(), 11, 16)).expect("engine a"));
    let b = Arc::new(DecisionEngine::new(make_config(tmp_b.path(), 99, 0)).expect("engine b"));
    let qs = questions();

    let a1 = a.decide("alpha beta gamma", &qs, &MediaInput::default(), None).expect("a1");
    assert!(!Arc::ptr_eq(&a.service(), &b.service()));

    let async_a = AsyncDecisionEngine::new(a.clone());
    let a2 = block_on_ready(async_a.decide("alpha beta gamma", &qs, &MediaInput::default(), None))
        .expect("async decide");
    assert_eq!(a1.decisions, a2.decisions);

    let a_batch = block_on_ready(async_a.decide_many(&["x".to_string(), "y".to_string()], &qs, None))
        .expect("async decide_many");
    assert_eq!(a_batch.len(), 2);

    // 显式不可用的 MLX 后端在默认 features 下 fail-closed。
    let mut mlx_cfg = make_config(tmp_a.path(), 1, 0);
    mlx_cfg.encoder_backend = EncoderBackendChoice::Mlx;
    mlx_cfg.model_id = Some("local-model".to_string());
    let mlx_err = match DecisionEngine::new(mlx_cfg) {
        Ok(_) => panic!("mlx must fail closed on non-Apple build without mlx registration"),
        Err(err) => err,
    };
    assert_eq!(mlx_err.code, ErrorCode::BackendUnavailable);
    assert!(mlx_err.message.contains("mlx") || mlx_err.message.contains("MLX"));

    b.shutdown();
}

fn options_contains(spec: &QuestionSpec, value: &str) -> bool {
    match spec {
        QuestionSpec::Choice { options, .. } => options.iter().any(|o| o == value),
        _ => false,
    }
}
