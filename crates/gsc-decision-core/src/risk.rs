//! 风险估计（`P(error)` 逻辑回归）与 hard gate 判定。
//!
//! 行为真源：`~/code/tools/decision-cascade/src/risk.py`（v1.16.4）。
//! 契约锚：REQ-RISK-FEATURES-1（六维特征逐项复刻 `decision_features`）、
//! REQ-RISK-MODEL-2（`fit_logistic` IRLS 与 `ErrorRiskModel` 序列化/按名取特征）、
//! REQ-RISK-GATE-3（`gate_verdict` / `gate_rejected` 与 `delta` 重算）。

use serde_json::{Map, Value};

use crate::error::{ErrorCode, GscDecisionError};
use crate::schema::DecisionResult;

/// 风险模型完整特征序（顺序即 `weights` 的绑定顺序，REQ-RISK-FEATURES-1）。
pub const FEATURE_NAMES: [&str; 6] = [
    "confidence",
    "entropy",
    "margin",
    "log_odds_gap",
    "n_classes",
    "noul_logit",
];

/// 旧格式 `risk.json`（三个权重）使用的特征子集。
pub const LEGACY_FEATURE_NAMES: [&str; 3] = ["confidence", "entropy", "margin"];

/// L2 逻辑回归默认强度（`sklearn` 约定：越大正则越强）。
pub const RISK_C_DEFAULT: f64 = 0.2;

/// few-shot 重训风险模型所需的新问题最小标注样本数。
pub const RISK_FEW_SHOT_MIN_N: usize = 10;

/// 决策结果的概率分布向量（`noul` → `[p, 1 - p]`）。
///
/// `choice`/`score` 取 `probabilities` 的值；为空时退化为 `[confidence]`；
/// 总和为正时归一化，否则原样返回。与 `risk.py::decision_distribution` 一致。
pub fn decision_distribution(d: &DecisionResult) -> Vec<f64> {
    match d {
        DecisionResult::Noul(result) => vec![result.noul, 1.0 - result.noul],
        DecisionResult::Choice(result) => {
            normalize_distribution(if result.probabilities.is_empty() {
                vec![result.confidence]
            } else {
                result.probabilities.values().copied().collect()
            })
        }
        DecisionResult::Score(result) => {
            normalize_distribution(if result.probabilities.is_empty() {
                vec![result.confidence]
            } else {
                result.probabilities.values().copied().collect()
            })
        }
    }
}

fn normalize_distribution(values: Vec<f64>) -> Vec<f64> {
    let total: f64 = values.iter().sum();
    if total > 0.0 {
        values.into_iter().map(|value| value / total).collect()
    } else {
        values
    }
}

/// 决策的六维风险特征（顺序 = [`FEATURE_NAMES`]）。
///
/// - `confidence`：分布最大概率；
/// - `entropy`：归一化熵 `-Σ p·ln(clip(p, 1e-12, 1)) / ln(n)`（`n = 1` 时 `0.0`）；
/// - `margin`：`order[0] - order[1]`（`n = 1` 时 `1.0`）；
/// - `log_odds_gap`：`ln(clip(p1, 1e-12)) - ln(clip(p2, 1e-12))`（`n = 1` 时 `0.0`）；
/// - `n_classes`：分布长度；
/// - `noul_logit`：仅 `noul` 为 `ln(p / (1 - p))`（`p = clip(noul, 1e-12, 1 - 1e-12)`），否则 `0.0`。
pub fn decision_features(d: &DecisionResult) -> [f64; 6] {
    let distribution = decision_distribution(d);
    let n_classes = distribution.len();
    let mut order = distribution.clone();
    order.sort_by(|left, right| right.total_cmp(left));
    // `decision_distribution` 恒返回至少一个元素（noul 两个；choice/score 退化为 [confidence]）。
    let confidence = order[0];
    let (entropy, margin, log_odds_gap) = if n_classes > 1 {
        let entropy = -(distribution
            .iter()
            .map(|probability| probability * probability.clamp(1e-12, 1.0).ln())
            .sum::<f64>())
            / (n_classes as f64).ln();
        let margin = order[0] - order[1];
        let log_odds_gap = order[0].max(1e-12).ln() - order[1].max(1e-12).ln();
        (entropy, margin, log_odds_gap)
    } else {
        (0.0, 1.0, 0.0)
    };
    let noul_logit = match d {
        DecisionResult::Noul(result) => {
            let p = result.noul.clamp(1e-12, 1.0 - 1e-12);
            (p / (1.0 - p)).ln()
        }
        DecisionResult::Choice(_) | DecisionResult::Score(_) => 0.0,
    };
    [
        confidence,
        entropy,
        margin,
        log_odds_gap,
        n_classes as f64,
        noul_logit,
    ]
}

/// 一批决策的特征矩阵（行序保持输入顺序）。
pub fn features_matrix(rows: &[DecisionResult]) -> Vec<[f64; 6]> {
    rows.iter().map(decision_features).collect()
}

/// 稳定 sigmoid：`z >= 0` 用 `1 / (1 + e^-z)`，否则 `e^z / (1 + e^z)`。
pub(crate) fn sigmoid(z: f64) -> f64 {
    if z >= 0.0 {
        1.0 / (1.0 + (-z).exp())
    } else {
        let exp_z = z.exp();
        exp_z / (1.0 + exp_z)
    }
}

/// L2 逻辑回归（IRLS 牛顿法）拟合 `P(label = 1)`。
///
/// 最小化 `0.5·||w||² + c·Σ logloss`（`bias` 不正则）；样本行数 `< 2` 或标签只有
/// 一个类别时返回零权重与基线 `bias = ln(p / (1 - p))`（`p = clip(mean, 1e-6, 1 - 1e-6)`）。
///
/// # Panics
/// `features.len() != labels.len()` 或 `c <= 0.0` 时 panic（对应参考实现的 `ValueError`）。
pub fn fit_logistic(
    features: &[[f64; 6]],
    labels: &[f64],
    c: f64,
    max_iter: usize,
    tol: f64,
) -> (Vec<f64>, f64) {
    assert_eq!(
        features.len(),
        labels.len(),
        "features rows {} != labels length {}",
        features.len(),
        labels.len()
    );
    assert!(c > 0.0, "L2 strength C must be > 0, got {c}");
    const N_FEATURES: usize = 6;
    const DIM: usize = N_FEATURES + 1;
    if features.len() < 2 || distinct_label_count(labels) < 2 {
        let mean = labels.iter().sum::<f64>() / (labels.len() as f64);
        let p = mean.clamp(1e-6, 1.0 - 1e-6);
        return (vec![0.0; N_FEATURES], (p / (1.0 - p)).ln());
    }
    let mut weights = [0.0_f64; N_FEATURES];
    let mut bias = 0.0_f64;
    for _ in 0..max_iter {
        let probabilities: Vec<f64> = features
            .iter()
            .map(|row| {
                let mut z = bias;
                for (weight, value) in weights.iter().zip(row.iter()) {
                    z += weight * value;
                }
                sigmoid(z)
            })
            .collect();
        let mut grad = [0.0_f64; DIM];
        grad[..N_FEATURES].copy_from_slice(&weights);
        for (row, (probability, label)) in
            features.iter().zip(probabilities.iter().zip(labels.iter()))
        {
            let residual = probability - label;
            for index in 0..N_FEATURES {
                grad[index] += c * row[index] * residual;
            }
            grad[N_FEATURES] += c * residual;
        }
        if grad.iter().all(|value| value.abs() < tol) {
            break;
        }
        // 牛顿权重 p(1-p) 的下界，避免退化步。
        let scale: Vec<f64> = probabilities
            .iter()
            .map(|probability| (probability * (1.0 - probability)).max(1e-12))
            .collect();
        let mut hessian = [[0.0_f64; DIM]; DIM];
        for (index, h_row) in hessian.iter_mut().enumerate().take(N_FEATURES) {
            h_row[index] = 1.0 + 1e-8;
        }
        for (row, row_scale) in features.iter().zip(scale.iter()) {
            for left in 0..N_FEATURES {
                for right in left..N_FEATURES {
                    hessian[left][right] += c * row[left] * row[right] * row_scale;
                }
                hessian[left][N_FEATURES] += c * row[left] * row_scale;
            }
        }
        for left in 0..N_FEATURES {
            for right in (left + 1)..N_FEATURES {
                hessian[right][left] = hessian[left][right];
            }
            hessian[N_FEATURES][left] = hessian[left][N_FEATURES];
        }
        hessian[N_FEATURES][N_FEATURES] = c * scale.iter().sum::<f64>() + 1e-8;
        let Some(step) = solve_linear_system(hessian, grad) else {
            break;
        };
        for (w, s) in weights.iter_mut().zip(step.iter()) {
            *w -= *s;
        }
        bias -= step[N_FEATURES];
    }
    (weights.to_vec(), bias)
}

fn distinct_label_count(labels: &[f64]) -> usize {
    let mut unique: Vec<f64> = Vec::new();
    for label in labels {
        if !unique.iter().any(|seen| seen == label) {
            unique.push(*label);
        }
    }
    unique.len()
}

/// 高斯消元（部分主元）求解 7x7 线性方程组；奇异或非有限输出返回 `None`。
fn solve_linear_system(mut matrix: [[f64; 7]; 7], mut rhs: [f64; 7]) -> Option<[f64; 7]> {
    const N: usize = 7;
    for column in 0..N {
        let mut pivot_row = column;
        let mut pivot_abs = matrix[column][column].abs();
        for (row, m_row) in matrix.iter().enumerate().take(N).skip(column + 1) {
            let candidate = m_row[column].abs();
            if candidate > pivot_abs {
                pivot_abs = candidate;
                pivot_row = row;
            }
        }
        if !pivot_abs.is_finite() || pivot_abs == 0.0 {
            return None;
        }
        if pivot_row != column {
            matrix.swap(column, pivot_row);
            rhs.swap(column, pivot_row);
        }
        let pivot = matrix[column][column];
        for row in (column + 1)..N {
            let factor = matrix[row][column] / pivot;
            if factor == 0.0 {
                continue;
            }
            for k in column..N {
                matrix[row][k] -= factor * matrix[column][k];
            }
            rhs[row] -= factor * rhs[column];
        }
    }
    let mut solution = [0.0_f64; N];
    for row in (0..N).rev() {
        let mut value = rhs[row];
        for k in (row + 1)..N {
            value -= matrix[row][k] * solution[k];
        }
        solution[row] = value / matrix[row][row];
    }
    if solution.iter().any(|value| !value.is_finite()) {
        return None;
    }
    Some(solution)
}

/// 按 `FEATURE_NAMES` 顺序对 6 维特征行批量预测错误概率。
///
/// # Panics
/// `weights.len() != 6` 时 panic：无特征名映射的批量预测只接受完整特征序。
pub fn predict_error_proba(weights: &[f64], bias: f64, features: &[[f64; 6]]) -> Vec<f64> {
    assert_eq!(
        weights.len(),
        FEATURE_NAMES.len(),
        "weights length {} must equal {}",
        weights.len(),
        FEATURE_NAMES.len()
    );
    features
        .iter()
        .map(|row| {
            let mut z = bias;
            for (weight, value) in weights.iter().zip(row.iter()) {
                z += weight * value;
            }
            sigmoid(z)
        })
        .collect()
}

/// hard gate 判定：`delta > 0` 放宽、`delta < 0` 收紧（REQ-RISK-GATE-3）。
///
/// - `gate` 为 `None` 或空/假值 → `(true, [])`；
/// - 有 `excess` 对象 → 逐键比较 `float(value) > delta`，返回 `(worse.is_empty(), worse)`；
/// - 否则取记录的 `accepted`（缺省 `true`）与 `worse`（缺省空）。
///
/// # Panics
/// `gate` 为非空非对象，或 `excess`/`worse` 形状非法（对应参考实现的属性错误）。
pub fn gate_verdict(gate: Option<&Value>, delta: f64) -> (bool, Vec<String>) {
    let Some(gate) = gate else {
        return (true, Vec::new());
    };
    if !python_truthy(gate) {
        return (true, Vec::new());
    }
    let object = gate
        .as_object()
        .expect("gate must be a JSON object when non-empty");
    if let Some(excess) = object.get("excess") {
        if !excess.is_null() {
            let excess_object = excess
                .as_object()
                .expect("gate.excess must be a JSON object");
            let delta_text = format_general(delta, 6);
            let mut worse = Vec::new();
            for (key, value) in excess_object {
                let threshold = value
                    .as_f64()
                    .expect("gate.excess values must be JSON numbers");
                if threshold > delta {
                    worse.push(format!(
                        "{key}: превышение {} > {}",
                        format_general(threshold, 4),
                        delta_text
                    ));
                }
            }
            return (worse.is_empty(), worse);
        }
    }
    let accepted = match object.get("accepted") {
        None => true,
        Some(value) => python_truthy(value),
    };
    let worse = match object.get("worse") {
        None => Vec::new(),
        Some(Value::Array(items)) => items
            .iter()
            .map(|item| match item {
                Value::String(text) => text.clone(),
                other => other.to_string(),
            })
            .collect(),
        Some(_) => panic!("gate.worse must be a JSON array"),
    };
    (accepted, worse)
}

/// 是否存在明确的 hard gate 拒绝（未测量 → 不拒绝）。
pub fn gate_rejected(gate: Option<&Value>) -> bool {
    !gate_verdict(gate, 0.0).0
}

fn python_truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(flag) => *flag,
        Value::Number(number) => {
            number.as_f64().expect("JSON numbers always convert to f64") != 0.0
        }
        Value::String(text) => !text.is_empty(),
        Value::Array(items) => !items.is_empty(),
        Value::Object(map) => !map.is_empty(),
    }
}

/// 复刻 Python `format(value, ".{precision}g")`：科学计数法阈值 `exp < -4 || exp >= precision`，
/// 去掉尾随零与孤立小数点，指数带符号且至少两位（如 `1e-05` / `1.235e+05`）。
fn format_general(value: f64, precision: usize) -> String {
    let precision = precision.max(1);
    if value.is_nan() {
        return "nan".to_string();
    }
    if value.is_infinite() {
        return if value > 0.0 { "inf" } else { "-inf" }.to_string();
    }
    let scientific = format!("{:.*e}", precision - 1, value);
    let (mantissa, exponent) = scientific
        .split_once('e')
        .expect("scientific formatting always contains an exponent");
    let exponent: i32 = exponent.parse().expect("exponent is an integer");
    let negative = mantissa.starts_with('-');
    let unsigned = mantissa.strip_prefix('-').unwrap_or(mantissa);
    let digits: String = unsigned.chars().filter(|c| *c != '.').collect();
    let sign = if negative { "-" } else { "" };
    if exponent < -4 || exponent >= precision as i32 {
        let trimmed = digits.trim_end_matches('0');
        let head = &trimmed[..1];
        let tail = &trimmed[1..];
        if tail.is_empty() {
            format!("{sign}{head}e{exponent:+03}")
        } else {
            format!("{sign}{head}.{tail}e{exponent:+03}")
        }
    } else if exponent < 0 {
        let zeros = "0".repeat((-exponent - 1) as usize);
        let fraction = digits.trim_end_matches('0');
        if fraction.is_empty() {
            format!("{sign}0")
        } else {
            format!("{sign}0.{zeros}{fraction}")
        }
    } else {
        let integer_len = (exponent + 1) as usize;
        if integer_len >= digits.len() {
            let integer = format!("{digits}{}", "0".repeat(integer_len - digits.len()));
            format!("{sign}{integer}")
        } else {
            let integer = &digits[..integer_len];
            let fraction = digits[integer_len..].trim_end_matches('0');
            if fraction.is_empty() {
                format!("{sign}{integer}")
            } else {
                format!("{sign}{integer}.{fraction}")
            }
        }
    }
}

fn feature_index(name: &str) -> Option<usize> {
    FEATURE_NAMES.iter().position(|known| *known == name)
}

fn feature_value(name: &str, features: &[f64; 6]) -> f64 {
    match feature_index(name) {
        Some(index) => features[index],
        None => panic!("unknown risk feature name '{name}'"),
    }
}

fn invalid_argument(message: impl Into<String>) -> GscDecisionError {
    GscDecisionError::new(ErrorCode::RequestInvalid, message)
}

fn validate_geometry(weights: &[f64], feature_names: &[String]) -> Result<(), GscDecisionError> {
    if weights.len() != feature_names.len() {
        return Err(invalid_argument(format!(
            "weights size {} != feature_names {}",
            weights.len(),
            feature_names.len()
        )));
    }
    let unknown: Vec<&str> = feature_names
        .iter()
        .filter(|name| feature_index(name).is_none())
        .map(String::as_str)
        .collect();
    if !unknown.is_empty() {
        return Err(invalid_argument(format!(
            "unknown feature_names {unknown:?}; known: {FEATURE_NAMES:?}"
        )));
    }
    Ok(())
}

fn default_feature_names(weights_len: usize) -> Result<Vec<String>, GscDecisionError> {
    if weights_len == LEGACY_FEATURE_NAMES.len() {
        Ok(LEGACY_FEATURE_NAMES
            .iter()
            .map(|name| (*name).to_string())
            .collect())
    } else if weights_len == FEATURE_NAMES.len() {
        Ok(FEATURE_NAMES
            .iter()
            .map(|name| (*name).to_string())
            .collect())
    } else {
        Err(invalid_argument(format!(
            "weights size {weights_len} cannot infer feature_names (expected {} legacy or {} full features)",
            LEGACY_FEATURE_NAMES.len(),
            FEATURE_NAMES.len()
        )))
    }
}

fn json_number(value: f64) -> Value {
    serde_json::Number::from_f64(value)
        .map(Value::Number)
        .unwrap_or_else(|| panic!("risk model value {value} is not a finite JSON number"))
}

/// 逻辑回归 `P(error)` 估计器（REQ-RISK-MODEL-2）。
///
/// `feature_names` 是 `weights` 绑定的特征名序列；每个名字必须属于
/// [`FEATURE_NAMES`]，预测时按名字从 [`decision_features`] 取对应分量。
#[derive(Clone, Debug, PartialEq)]
pub struct ErrorRiskModel {
    pub weights: Vec<f64>,
    pub bias: f64,
    pub feature_names: Vec<String>,
    /// hard gate 结论（`{"accepted": bool, "worse": [...], "excess": {...}}`）；
    /// `None` 表示未做测量。显式拒绝的模型在级联中不启用。
    pub gate: Option<Value>,
}

impl ErrorRiskModel {
    /// 直接构造模型。
    ///
    /// # Panics
    /// `weights.len() != feature_names.len()` 或出现未知特征名时 panic
    /// （对应参考实现 `__post_init__` 的 `ValueError`）。
    pub fn new(
        weights: Vec<f64>,
        bias: f64,
        feature_names: Vec<String>,
        gate: Option<Value>,
    ) -> Self {
        if let Err(error) = validate_geometry(&weights, &feature_names) {
            panic!("invalid risk model: {}", error.message);
        }
        Self {
            weights,
            bias,
            feature_names,
            gate,
        }
    }

    /// 从 `risk.json` 载荷解析；缺少 `feature_names` 时按权重个数推断
    /// （3 → [`LEGACY_FEATURE_NAMES`]，6 → [`FEATURE_NAMES`]）。
    pub fn from_dict(value: &Value) -> Result<Self, GscDecisionError> {
        let object = value
            .as_object()
            .ok_or_else(|| invalid_argument("risk model payload must be a JSON object"))?;
        let raw_weights = object
            .get("weights")
            .ok_or_else(|| invalid_argument("risk model payload is missing 'weights'"))?
            .as_array()
            .ok_or_else(|| invalid_argument("risk model 'weights' must be an array"))?;
        if raw_weights.is_empty() {
            return Err(invalid_argument("risk model 'weights' must not be empty"));
        }
        let mut weights = Vec::with_capacity(raw_weights.len());
        for item in raw_weights {
            let weight = item
                .as_f64()
                .ok_or_else(|| invalid_argument("risk model 'weights' entries must be numbers"))?;
            if !weight.is_finite() {
                return Err(invalid_argument(
                    "risk model 'weights' entries must be finite",
                ));
            }
            weights.push(weight);
        }
        let bias = object
            .get("bias")
            .ok_or_else(|| invalid_argument("risk model payload is missing 'bias'"))?
            .as_f64()
            .ok_or_else(|| invalid_argument("risk model 'bias' must be a number"))?;
        if !bias.is_finite() {
            return Err(invalid_argument("risk model 'bias' must be finite"));
        }
        let feature_names = match object.get("feature_names") {
            None | Some(Value::Null) => default_feature_names(weights.len())?,
            Some(Value::Array(items)) => {
                let mut names = Vec::with_capacity(items.len());
                for item in items {
                    let name = item.as_str().ok_or_else(|| {
                        invalid_argument("risk model 'feature_names' entries must be strings")
                    })?;
                    names.push(name.to_string());
                }
                names
            }
            Some(_) => {
                return Err(invalid_argument(
                    "risk model 'feature_names' must be an array of strings",
                ))
            }
        };
        let gate = match object.get("gate") {
            None | Some(Value::Null) => None,
            Some(Value::Object(map)) => Some(Value::Object(map.clone())),
            Some(_) => {
                return Err(invalid_argument(
                    "risk model 'gate' must be a JSON object or null",
                ))
            }
        };
        validate_geometry(&weights, &feature_names)?;
        Ok(Self {
            weights,
            bias,
            feature_names,
            gate,
        })
    }

    /// 序列化为 `risk.json` 形状：`feature_names`、`weights`、`bias`，`gate` 非空时附加。
    ///
    /// # Panics
    /// 权重或偏置不是有限数（无法表示为 JSON number）时 panic。
    pub fn to_dict(&self) -> Value {
        let mut payload = Map::new();
        payload.insert(
            "feature_names".to_string(),
            Value::Array(
                self.feature_names
                    .iter()
                    .cloned()
                    .map(Value::String)
                    .collect(),
            ),
        );
        payload.insert(
            "weights".to_string(),
            Value::Array(self.weights.iter().copied().map(json_number).collect()),
        );
        payload.insert("bias".to_string(), json_number(self.bias));
        if let Some(gate) = &self.gate {
            payload.insert("gate".to_string(), gate.clone());
        }
        Value::Object(payload)
    }

    fn linear_logit(&self, features: &[f64; 6]) -> f64 {
        let mut z = self.bias;
        for (name, weight) in self.feature_names.iter().zip(self.weights.iter()) {
            z += weight * feature_value(name, features);
        }
        z
    }

    /// 决策错误的预测概率（稳定 sigmoid）。
    pub fn predict_error(&self, d: &DecisionResult) -> f64 {
        sigmoid(self.linear_logit(&decision_features(d)))
    }

    /// 预测概率超过风险预算时需要升级（`predict_error > budget`）。
    pub fn should_escalate(&self, d: &DecisionResult, budget: f64) -> bool {
        self.predict_error(d) > budget
    }

    /// 对按 [`FEATURE_NAMES`] 顺序排列的特征行批量预测，按本模型的 `feature_names` 取列。
    pub fn predict_proba_rows(&self, features: &[[f64; 6]]) -> Vec<f64> {
        features
            .iter()
            .map(|row| sigmoid(self.linear_logit(row)))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::schema::{ChoiceResult, NoulResult, ScoreResult};
    use indexmap::IndexMap;
    use serde_json::json;

    fn approx(left: f64, right: f64, tol: f64) {
        assert!(
            (left - right).abs() <= tol,
            "expected {right:?} within {tol:?}, got {left:?}"
        );
    }

    fn noul(p: f64) -> DecisionResult {
        DecisionResult::Noul(NoulResult {
            r#type: "noul".to_string(),
            noul: p,
            confidence: (2.0 * p - 1.0).abs(),
        })
    }

    fn choice_with_confidence(entries: &[(&str, f64)], confidence: f64) -> DecisionResult {
        let mut probabilities = IndexMap::new();
        for (name, value) in entries {
            probabilities.insert((*name).to_string(), *value);
        }
        DecisionResult::Choice(ChoiceResult {
            r#type: "choice".to_string(),
            choice: entries
                .first()
                .map(|(name, _)| (*name).to_string())
                .unwrap_or_default(),
            probabilities,
            confidence,
        })
    }

    fn choice(entries: &[(&str, f64)]) -> DecisionResult {
        let confidence = entries
            .iter()
            .map(|(_, value)| *value)
            .fold(0.0_f64, f64::max);
        choice_with_confidence(entries, confidence)
    }

    fn score(levels: &[(&str, f64)]) -> DecisionResult {
        let mut probabilities = IndexMap::new();
        for (name, value) in levels {
            probabilities.insert((*name).to_string(), *value);
        }
        let legend: Vec<String> = levels.iter().map(|(name, _)| (*name).to_string()).collect();
        let score_value = levels
            .iter()
            .enumerate()
            .map(|(index, (_, probability))| index as f64 * probability)
            .sum();
        let confidence = levels
            .iter()
            .map(|(_, value)| *value)
            .fold(0.0_f64, f64::max);
        DecisionResult::Score(ScoreResult {
            r#type: "score".to_string(),
            score: score_value,
            probabilities,
            confidence,
            legend,
        })
    }

    #[test]
    fn decision_distribution_noul_choice_and_fallback() {
        let noul_dist = decision_distribution(&noul(0.8));
        assert_eq!(noul_dist.len(), 2);
        approx(noul_dist[0], 0.8, 1e-15);
        approx(noul_dist[1], 0.2, 1e-15);

        let full = decision_distribution(&choice(&[("a", 0.5), ("b", 0.3), ("c", 0.2)]));
        assert_eq!(full, vec![0.5, 0.3, 0.2]);

        let unnormalized = decision_distribution(&choice(&[("a", 2.0), ("b", 2.0)]));
        approx(unnormalized[0], 0.5, 1e-15);
        approx(unnormalized[1], 0.5, 1e-15);

        let zero_total = decision_distribution(&choice(&[("a", 0.0), ("b", 0.0)]));
        assert_eq!(zero_total, vec![0.0, 0.0]);

        let fallback = decision_distribution(&choice_with_confidence(&[], 0.8));
        assert_eq!(fallback, vec![1.0]);

        let score_dist = decision_distribution(&score(&[("low", 0.25), ("high", 0.75)]));
        assert_eq!(score_dist, vec![0.25, 0.75]);
    }

    #[test]
    fn decision_features_noul_formula() {
        let high = decision_features(&noul(0.8));
        approx(high[0], 0.8, 1e-15);
        approx(high[1], 0.721_928_094_887_362_3, 1e-12);
        approx(high[2], 0.6, 1e-15);
        approx(high[3], 2.0_f64.ln().mul_add(2.0, 0.0), 1e-12);
        approx(high[4], 2.0, 1e-15);
        approx(high[5], 4.0_f64.ln(), 1e-12);

        let low = decision_features(&noul(0.3));
        approx(low[0], 0.7, 1e-15);
        approx(low[2], 0.4, 1e-15);
        approx(low[3], (0.7_f64 / 0.3).ln(), 1e-12);
        approx(low[5], (0.3_f64 / 0.7).ln(), 1e-12);
        assert!(low[5] < 0.0);
    }

    #[test]
    fn decision_features_choice_and_score_formula() {
        let distribution = [0.5_f64, 0.3, 0.2];
        let expected_entropy =
            -(distribution.iter().map(|p| p * p.ln()).sum::<f64>()) / 3.0_f64.ln();
        let choice_features = decision_features(&choice(&[("a", 0.5), ("b", 0.3), ("c", 0.2)]));
        approx(choice_features[0], 0.5, 1e-15);
        approx(choice_features[1], expected_entropy, 1e-12);
        approx(choice_features[2], 0.2, 1e-15);
        approx(choice_features[3], (0.5_f64 / 0.3).ln(), 1e-12);
        approx(choice_features[4], 3.0, 1e-15);
        approx(choice_features[5], 0.0, 1e-15);

        let score_features =
            decision_features(&score(&[("low", 0.1), ("mid", 0.2), ("high", 0.7)]));
        approx(score_features[0], 0.7, 1e-15);
        approx(score_features[2], 0.5, 1e-15);
        approx(score_features[3], (0.7_f64 / 0.2).ln(), 1e-12);
        approx(score_features[4], 3.0, 1e-15);
        approx(score_features[5], 0.0, 1e-15);

        let rows = features_matrix(&[
            choice(&[("a", 0.5), ("b", 0.3), ("c", 0.2)]),
            score(&[("low", 0.1), ("mid", 0.2), ("high", 0.7)]),
        ]);
        assert_eq!(rows, vec![choice_features, score_features]);
    }

    #[test]
    fn decision_features_single_outcome_and_clipping() {
        let single = decision_features(&choice_with_confidence(&[], 0.9));
        assert_eq!(single, [1.0, 0.0, 1.0, 0.0, 1.0, 0.0]);

        let clipped = decision_features(&choice(&[("a", 1.0), ("b", 0.0)]));
        approx(clipped[0], 1.0, 1e-15);
        approx(clipped[1], 0.0, 1e-15);
        approx(clipped[2], 1.0, 1e-15);
        approx(clipped[3], 1e-12_f64.ln().abs(), 1e-9);
        approx(clipped[4], 2.0, 1e-15);
        approx(clipped[5], 0.0, 1e-15);
    }

    #[test]
    fn fit_logistic_separates_correct_from_error() {
        let features = [
            [0.95, 0.1, 0.7, 3.0, 2.0, 2.2],
            [0.55, 0.6, 0.1, 0.2, 2.0, 0.2],
            [0.90, 0.2, 0.6, 2.5, 2.0, 2.0],
            [0.60, 0.5, 0.2, 0.4, 2.0, 0.4],
        ];
        let labels = [0.0, 1.0, 0.0, 1.0];
        let (weights, bias) = fit_logistic(&features, &labels, RISK_C_DEFAULT, 100, 1e-9);
        assert_eq!(weights.len(), FEATURE_NAMES.len());
        assert!(weights.iter().all(|weight| weight.is_finite()));
        assert!(bias.is_finite());
        assert!(weights[0] < 0.0, "confidence must lower error risk");
        let predictions = predict_error_proba(&weights, bias, &features);
        assert!(predictions[0] < 0.5 && predictions[1] > 0.5);
        assert!(predictions[2] < 0.5 && predictions[3] > 0.5);

        let (zero_weights, zero_bias) = fit_logistic(&features, &labels, RISK_C_DEFAULT, 0, 1e-9);
        assert_eq!(zero_weights, vec![0.0; FEATURE_NAMES.len()]);
        assert_eq!(zero_bias, 0.0);
    }

    #[test]
    fn fit_logistic_bias_is_unregularized_and_weights_shrink_to_zero() {
        let features = [[0.0_f64; 6]; 4];
        let labels = [1.0, 1.0, 1.0, 0.0];
        let (weights, bias) = fit_logistic(&features, &labels, RISK_C_DEFAULT, 200, 1e-12);
        assert!(weights.iter().all(|weight| weight.abs() < 1e-15));
        approx(bias, 3.0_f64.ln(), 1e-8);
    }

    #[test]
    fn fit_logistic_single_class_and_short_input() {
        let features = [[0.5, 0.1, 0.1, 0.1, 2.0, 0.0]; 3];
        let (weights, bias) = fit_logistic(&features, &[1.0, 1.0, 1.0], RISK_C_DEFAULT, 100, 1e-8);
        assert_eq!(weights, vec![0.0; FEATURE_NAMES.len()]);
        let p: f64 = 1.0 - 1e-6;
        approx(bias, (p / (1.0 - p)).ln(), 1e-12);

        let (single_weights, single_bias) =
            fit_logistic(&features[..1], &[0.5], RISK_C_DEFAULT, 100, 1e-8);
        assert_eq!(single_weights, vec![0.0; FEATURE_NAMES.len()]);
        assert_eq!(single_bias, 0.0);

        let (empty_weights, empty_bias) = fit_logistic(&[], &[], RISK_C_DEFAULT, 100, 1e-8);
        assert_eq!(empty_weights, vec![0.0; FEATURE_NAMES.len()]);
        assert!(empty_bias.is_nan());
    }

    #[test]
    fn fit_logistic_rejects_invalid_arguments() {
        let rows_mismatch = std::panic::catch_unwind(|| {
            fit_logistic(&[[0.5_f64; 6]], &[0.0, 1.0], RISK_C_DEFAULT, 100, 1e-8)
        });
        assert!(rows_mismatch.is_err());
        let zero_c = std::panic::catch_unwind(|| {
            fit_logistic(&[[0.5_f64; 6], [0.1_f64; 6]], &[0.0, 1.0], 0.0, 100, 1e-8)
        });
        assert!(zero_c.is_err());
        let negative_c = std::panic::catch_unwind(|| {
            fit_logistic(&[[0.5_f64; 6], [0.1_f64; 6]], &[0.0, 1.0], -0.2, 100, 1e-8)
        });
        assert!(negative_c.is_err());
    }

    #[test]
    fn error_risk_model_legacy_predict_is_monotonic() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<ErrorRiskModel>();

        let names: Vec<String> = LEGACY_FEATURE_NAMES
            .iter()
            .map(|name| (*name).to_string())
            .collect();
        let model = ErrorRiskModel::new(vec![-2.0, 0.0, 0.0], 1.0, names, None);
        let confident = model.predict_error(&noul(0.9));
        let uncertain = model.predict_error(&noul(0.5));
        approx(confident, 0.310_025_518_872_387_55, 1e-12);
        approx(uncertain, 0.5, 1e-15);
        assert!(uncertain > confident);

        assert!(model.should_escalate(&noul(0.9), 0.2));
        assert!(!model.should_escalate(&noul(0.9), 0.4));
        assert!(model.should_escalate(&noul(0.5), 0.49));
        assert!(!model.should_escalate(&noul(0.5), 0.5));
    }

    #[test]
    fn error_risk_model_predict_proba_rows_maps_feature_subset() {
        let model = ErrorRiskModel::new(
            vec![2.0, -1.0],
            0.5,
            vec!["entropy".to_string(), "confidence".to_string()],
            None,
        );
        let decision = choice(&[("a", 0.5), ("b", 0.3), ("c", 0.2)]);
        let row = decision_features(&decision);
        let entropy =
            -(0.5_f64 * 0.5_f64.ln() + 0.3 * 0.3_f64.ln() + 0.2 * 0.2_f64.ln()) / 3.0_f64.ln();
        approx(row[1], entropy, 1e-12);
        let expected = sigmoid(0.5 + 2.0 * entropy - 1.0 * 0.5);
        let model_prediction = model.predict_proba_rows(&[row])[0];
        approx(model_prediction, expected, 1e-12);
        approx(model.predict_error(&decision), model_prediction, 1e-12);
    }

    #[test]
    fn error_risk_model_from_dict_defaults_and_roundtrip() {
        let legacy = ErrorRiskModel::from_dict(&json!({
            "weights": [-1.0, 0.5, 0.0],
            "bias": 0.25
        }))
        .expect("legacy payload");
        assert_eq!(
            legacy.feature_names,
            LEGACY_FEATURE_NAMES
                .iter()
                .map(|name| (*name).to_string())
                .collect::<Vec<_>>()
        );
        assert_eq!(legacy.gate, None);
        assert!(!legacy.to_dict().as_object().unwrap().contains_key("gate"));
        assert!(legacy.predict_error(&noul(0.8)).is_finite());

        let full = ErrorRiskModel::from_dict(&json!({
            "weights": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
            "bias": -0.5,
            "feature_names": FEATURE_NAMES,
            "gate": null
        }))
        .expect("full payload");
        assert_eq!(
            full.feature_names,
            FEATURE_NAMES
                .iter()
                .map(|name| (*name).to_string())
                .collect::<Vec<_>>()
        );
        assert_eq!(full.gate, None);
        let roundtripped =
            ErrorRiskModel::from_dict(&full.to_dict()).expect("roundtrip full payload");
        assert_eq!(roundtripped, full);

        let null_names = ErrorRiskModel::from_dict(&json!({
            "weights": [-1.0, 0.5, 0.0],
            "bias": 0.0,
            "feature_names": null
        }))
        .expect("null feature_names defaults to legacy");
        assert_eq!(null_names.feature_names, legacy.feature_names);

        let gated = ErrorRiskModel::from_dict(&json!({
            "weights": [1.0],
            "bias": 0.0,
            "feature_names": ["confidence"],
            "gate": {"accepted": false, "worse": ["coverage"]}
        }))
        .expect("gated payload");
        assert_eq!(
            gated.gate,
            Some(json!({"accepted": false, "worse": ["coverage"]}))
        );
        let gated_roundtrip = ErrorRiskModel::from_dict(&gated.to_dict()).expect("gated roundtrip");
        assert_eq!(gated_roundtrip, gated);
    }

    #[test]
    fn error_risk_model_from_dict_rejects_invalid_payloads() {
        let reject = |payload: Value| {
            let error = ErrorRiskModel::from_dict(&payload).expect_err("payload must be rejected");
            assert_eq!(error.code, ErrorCode::RequestInvalid);
        };
        reject(json!([]));
        reject(json!("weights"));
        reject(json!({"bias": 0.0}));
        reject(json!({"weights": [], "bias": 0.0}));
        reject(json!({"weights": ["a"], "bias": 0.0}));
        reject(json!({"weights": [1.0]}));
        reject(json!({"weights": [1.0], "bias": "x"}));
        reject(json!({"weights": [1.0], "bias": 0.0, "feature_names": ["wat"]}));
        reject(json!({"weights": [1.0, 2.0], "bias": 0.0, "feature_names": ["confidence"]}));
        reject(json!({"weights": [1.0], "bias": 0.0, "feature_names": "confidence"}));
        reject(json!({"weights": [1.0], "bias": 0.0, "feature_names": [1]}));
        reject(json!({"weights": [1.0, 2.0, 3.0, 4.0], "bias": 0.0}));
        reject(json!({"weights": [1.0], "bias": 0.0, "gate": true}));
    }

    #[test]
    fn gate_verdict_and_rejection_branches() {
        assert_eq!(gate_verdict(None, 0.0), (true, Vec::new()));
        assert_eq!(gate_verdict(Some(&json!(null)), 0.0), (true, Vec::new()));
        assert_eq!(gate_verdict(Some(&json!(false)), 0.0), (true, Vec::new()));
        assert_eq!(gate_verdict(Some(&json!(0)), 0.0), (true, Vec::new()));
        assert_eq!(gate_verdict(Some(&json!({})), 0.0), (true, Vec::new()));

        let rejected = json!({"accepted": false, "worse": ["coverage"]});
        assert_eq!(
            gate_verdict(Some(&rejected), 0.0),
            (false, vec!["coverage".to_string()])
        );
        assert!(gate_rejected(Some(&rejected)));
        assert!(!gate_rejected(None));
        assert!(!gate_rejected(Some(&json!({}))));

        let accepted = json!({"accepted": true, "worse": []});
        assert_eq!(gate_verdict(Some(&accepted), 0.0), (true, Vec::new()));
        assert!(!gate_rejected(Some(&accepted)));

        let default_accepted = json!({"worse": ["coverage"]});
        assert_eq!(
            gate_verdict(Some(&default_accepted), 0.0),
            (true, vec!["coverage".to_string()])
        );

        let empty_excess = json!({"accepted": false, "worse": ["stored"], "excess": {}});
        assert_eq!(gate_verdict(Some(&empty_excess), 0.0), (true, Vec::new()));
        assert!(!gate_rejected(Some(&empty_excess)));
    }

    #[test]
    fn gate_verdict_excess_recomputes_with_delta() {
        let gate = json!({
            "accepted": false,
            "worse": ["stored"],
            "excess": {"accuracy": 0.02, "coverage": 0.05, "margin": 0.01}
        });
        assert_eq!(
            gate_verdict(Some(&gate), 0.03),
            (false, vec!["coverage: превышение 0.05 > 0.03".to_string()])
        );
        assert_eq!(gate_verdict(Some(&gate), 0.06), (true, Vec::new()));
        assert_eq!(
            gate_verdict(Some(&gate), 0.0),
            (
                false,
                vec![
                    "accuracy: превышение 0.02 > 0".to_string(),
                    "coverage: превышение 0.05 > 0".to_string(),
                    "margin: превышение 0.01 > 0".to_string(),
                ]
            )
        );
        assert_eq!(
            gate_verdict(Some(&gate), -0.01),
            (
                false,
                vec![
                    "accuracy: превышение 0.02 > -0.01".to_string(),
                    "coverage: превышение 0.05 > -0.01".to_string(),
                    "margin: превышение 0.01 > -0.01".to_string(),
                ]
            )
        );
        assert!(gate_rejected(Some(&gate)));
        assert!(!gate_rejected(Some(&json!({"excess": {"margin": 0.0}}))));

        let scientific = json!({"excess": {"lat": 1.25e-5}});
        assert_eq!(gate_verdict(Some(&scientific), 2e-5), (true, Vec::new()));
        let scientific_gate = json!({"excess": {"lat": 1.25e-5, "speed": 10.0}});
        assert_eq!(
            gate_verdict(Some(&scientific_gate), 1e-5),
            (
                false,
                vec![
                    "lat: превышение 1.25e-05 > 1e-05".to_string(),
                    "speed: превышение 10 > 1e-05".to_string(),
                ]
            )
        );
    }
}
