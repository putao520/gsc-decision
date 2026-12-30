#![allow(clippy::result_large_err)]
//! TEST-GOLDEN-PACK-1 / TEST-GOLDEN-PARITY-1（pack 切片）：上游参考实现真实 `.pt` 夹具加载与前向对拍。
//!
//! 夹具来源：参考实现 decision-cascade v1.16.4（commit `a5642ae`，Apache-2.0）
//! `tests/fixtures/pack_v0.8.0.pt` 原样复制（PyTorch torch.save ZIP 格式，dim=8，linear 头，
//! temperature 均为 1.0）。期望值由 Python 标准库 `struct`/`math`/`hashlib` 从该 `.pt` 直接
//! 计算（不依赖 torch），误差门限 1e-5（REQ-COMPAT-PACK-3 / REQ-COMPAT-GOLDEN-1）。

use std::path::PathBuf;

use gsc_decision_core::error::ErrorCode;
use gsc_decision_core::heads::DecisionHeads;
use gsc_decision_core::question::{questions_signature, QuestionSpec};
use gsc_decision_core::schema::DecisionResult;
use indexmap::IndexMap;

fn fixture_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/pack_v0.8.0.pt")
}

fn assert_close(got: f64, expected: f64, label: &str) {
    assert!(
        (got - expected).abs() <= 1e-5,
        "{label}: got {got}, expected {expected} (tol 1e-5)"
    );
}

#[test]
fn reference_pack_v0_8_0_loads_and_matches_python_golden() {
    let path = fixture_path();
    assert!(path.is_file(), "upstream pack fixture must exist: {path:?}");
    let heads = DecisionHeads::load_checkpoint(&path, None).expect("load reference pack_v0.8.0.pt");

    assert_eq!(heads.dim, 8);
    assert_eq!(heads.choice_head, "linear");
    assert_eq!(heads.questions.len(), 3);

    let mut expected_questions = IndexMap::new();
    expected_questions.insert(
        "urgent".to_string(),
        QuestionSpec::Noul {
            instructions: "Is this urgent?".to_string(),
            criteria: None,
        },
    );
    expected_questions.insert(
        "team".to_string(),
        QuestionSpec::Choice {
            instructions: "Which team should handle it?".to_string(),
            options: vec![
                "billing".to_string(),
                "technical".to_string(),
                "sales".to_string(),
            ],
            criteria: None,
        },
    );
    expected_questions.insert(
        "severity".to_string(),
        QuestionSpec::Score {
            instructions: "How severe is it?".to_string(),
            levels: vec!["low".to_string(), "medium".to_string(), "high".to_string()],
            criteria: None,
        },
    );
    assert_eq!(heads.questions, expected_questions);
    assert_eq!(
        questions_signature(&heads.questions),
        "8df436b4480247b7",
        "questions_signature must match Python sha256(json.dumps(sort_keys=True))[:16]"
    );
    for (_, temp) in heads.temperatures() {
        assert!((temp - 1.0).abs() <= 1e-12);
    }

    let f_urgent = [0.1, -0.2, 0.3, -0.4, 0.5, -0.6, 0.7, -0.8];
    match heads
        .evaluate_single("urgent", &f_urgent)
        .expect("urgent forward")
    {
        DecisionResult::Noul(n) => {
            assert_close(n.noul, 0.39964848776851475, "urgent.noul");
            assert_close(n.confidence, 0.2007030244629705, "urgent.confidence");
        }
        other => panic!("expected noul result, got {other:?}"),
    }

    let f_team = [0.9, 0.1, -0.3, 0.4, -0.2, 0.6, -0.5, 0.2];
    match heads
        .evaluate_single("team", &f_team)
        .expect("team forward")
    {
        DecisionResult::Choice(c) => {
            assert_eq!(c.choice, "billing");
            assert_close(c.confidence, 0.3653077801242907, "team.confidence");
            assert_close(
                c.probabilities["billing"],
                0.3653077801242907,
                "team.billing",
            );
            assert_close(
                c.probabilities["technical"],
                0.3631785792845303,
                "team.technical",
            );
            assert_close(c.probabilities["sales"], 0.27151364059117894, "team.sales");
            let sum: f64 = c.probabilities.values().sum();
            assert!(
                (sum - 1.0).abs() <= 1e-12,
                "choice probs sum must be 1, got {sum}"
            );
        }
        other => panic!("expected choice result, got {other:?}"),
    }

    let f_severity = [-0.3, 0.4, 0.2, -0.1, -0.6, 0.5, 0.8, -0.7];
    match heads
        .evaluate_single("severity", &f_severity)
        .expect("severity forward")
    {
        DecisionResult::Score(s) => {
            assert_close(s.score, 0.7089407797645046, "severity.score");
            assert_close(s.confidence, 0.47642566608734804, "severity.confidence");
            assert_close(s.probabilities["low"], 0.47642566608734804, "severity.low");
            assert_close(
                s.probabilities["medium"],
                0.3382078880607993,
                "severity.medium",
            );
            assert_close(
                s.probabilities["high"],
                0.18536644585185263,
                "severity.high",
            );
        }
        other => panic!("expected score result, got {other:?}"),
    }

    // 未知问题名与维度不匹配必须显式报错（fail-closed，不静默截断）。
    let unknown_err = heads
        .evaluate_single("missing_question", &f_urgent)
        .expect_err("unknown question must error");
    assert_eq!(unknown_err.code, ErrorCode::InvalidQuestion);
    let dim_err = heads
        .evaluate_single("urgent", &[0.1, 0.2])
        .expect_err("dim mismatch must error");
    assert_eq!(dim_err.code, ErrorCode::RequestInvalid);
}
