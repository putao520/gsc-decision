#!/usr/bin/env python3
"""Generate deterministic Python-reference golden cases for REQ-COMPAT-GOLDEN-1.

Reference: ~/code/tools/decision-cascade v1.16.4 (commit a5642ae).
Pure stdlib: pure functions/classes/constants are lifted from reference files via
AST source nodes (no torch / numpy / scipy / pydantic imports). Modules that import
cleanly on stdlib (`src.packs_hub`, `src.pack_signing`) are imported directly.

Usage:
  python3 scripts/parity/generate_golden.py            # write golden/cases.json
  python3 scripts/parity/generate_golden.py --check    # verify byte-identical reproducibility
"""
from __future__ import annotations

import __future__
import argparse
import ast
import base64
import collections
import hashlib
import io
import json
import math
import os
from pathlib import Path
import pickle
import random
import struct
import sys
import tempfile
from types import ModuleType, SimpleNamespace
from typing import Any
import zipfile

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = Path(__file__).resolve().parent / "golden" / "cases.json"
REF_ROOT = Path(
    os.environ.get(
        "DECISION_REF_REPO",
        str(Path.home() / "code" / "tools" / "decision-cascade"),
    )
).resolve()

FUTURE_ANNOTATIONS = __future__.annotations.compiler_flag


class RefExtractor:
    """Load selected top-level AST nodes from reference files into real modules."""

    def __init__(self, root: Path):
        self.root = root
        self.counter = 0

    def load(self, rel_path: str, names: list[str], extra_globals: dict[str, Any] | None = None) -> dict[str, Any]:
        path = self.root / rel_path
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        wanted = set(names)
        body: list[ast.stmt] = []
        found: set[str] = set()
        for node in tree.body:
            node_name = None
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                node_name = node.name
            elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                node_name = node.targets[0].id
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                node_name = node.target.id
            if node_name in wanted and node_name not in found:
                body.append(node)
                found.add(node_name)
        missing = wanted - found
        if missing:
            raise RuntimeError(f"{rel_path}: AST nodes not found: {sorted(missing)}")
        self.counter += 1
        mod_name = f"_gsc_ref_ast_{self.counter}"
        module = ModuleType(mod_name)
        module.__file__ = str(path)
        sys.modules[mod_name] = module
        if extra_globals:
            module.__dict__.update(extra_globals)
        module_ast = ast.fix_missing_locations(ast.Module(body=body, type_ignores=[]))
        code = compile(module_ast, str(path), "exec", flags=FUTURE_ANNOTATIONS)
        exec(code, module.__dict__)
        return {name: module.__dict__[name] for name in names}


def build_reference_namespace() -> dict[str, Any]:
    if not (REF_ROOT / "src" / "sampler" / "questions.py").is_file():
        raise SystemExit(f"reference repo not found or invalid: {REF_ROOT}")
    from dataclasses import dataclass, field
    from typing import Literal

    sys.path.insert(0, str(REF_ROOT))
    import src.pack_signing as ref_signing  # type: ignore
    import src.packs_hub as ref_packs  # type: ignore
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

    ex = RefExtractor(REF_ROOT)

    q_names = [
        "NoulSpec",
        "ChoiceSpec",
        "ScoreSpec",
        "spec_to_dict",
        "spec_from_dict",
        "questions_signature",
        "template_signature",
        "build_prompt",
        "build_option_prompt",
    ]
    q = ex.load(
        "src/sampler/questions.py",
        q_names,
        {"hashlib": hashlib, "json": json, "dataclass": dataclass, "Any": Any},
    )

    s = ex.load(
        "src/schemas.py",
        [
            "NoulResult",
            "ChoiceResult",
            "ScoreResult",
            "normalize_probabilities",
            "validate_noul",
            "validate_distribution",
            "confidence_noul",
            "confidence_max",
            "SCHEMA_VERSION",
        ],
        {"dataclass": dataclass, "Literal": Literal, "Any": Any},
    )
    schema_all = {**q, **s}

    protocol = ex.load(
        "src/backends/protocol.py",
        [
            "result_to_answer",
            "_number",
            "_unit",
            "_probabilities",
            "answer_to_result",
            "spec_to_request",
            "_spec_type",
        ],
        {"math": math, "Any": Any, **schema_all},
    )

    usage = ex.load(
        "api/server/usage.py",
        ["SERVER_USAGE_FIELDS", "strip_server_usage"],
        {"frozenset": frozenset, "Any": Any},
    )

    # src/risk.py: gate_verdict (lines 202-227) and _sigmoid (lines 118-122) are pure Python.
    risk_pure = ex.load(
        "src/risk.py",
        ["_sigmoid", "gate_verdict"],
        {"math": math},
    )

    conf = ex.load(
        "src/conformal.py",
        [
            "min_certifiable_n",
            "clopper_pearson_upper",
            "validate_certificate",
            "DEFAULT_ALPHA",
            "DEFAULT_DELTA",
            "DEFAULT_MIN_COVERAGE",
            "SCHEMA_VERSION",
            "METHOD",
            "LEGACY_METHOD",
            "SELECTION_GRID_POINTS",
        ],
        {"math": math, "Path": Path, "Any": Any},
    )

    # src/backends/benefit.py: explore_weight (56), shrink_accuracy (70), decision_fingerprint (86).
    benefit = ex.load(
        "src/backends/benefit.py",
        ["explore_weight", "shrink_accuracy", "decision_fingerprint", "EXPLORE_WEIGHT_CAP"],
        {"math": math, "Any": Any},
    )

    feedback = ex.load(
        "src/feedback_store.py",
        [
            "check_record",
            "decision_to_record",
            "record_to_decision",
            "predicted_probability",
            "_probabilities",
            "KINDS",
            "KIND_RISK",
            "KIND_BENEFIT",
            "SCHEMA_VERSION",
        ],
        {
            "NoulResult": s["NoulResult"],
            "ChoiceResult": s["ChoiceResult"],
            "ScoreResult": s["ScoreResult"],
            "Any": Any,
        },
    )

    base_caps = ex.load(
        "src/backends/base.py",
        ["Capabilities", "BackendResult", "TEXT", "IMAGE", "VIDEO"],
        {"dataclass": dataclass, "field": field, "frozenset": frozenset},
    )
    base_helpers = ex.load(
        "src/backends/base.py",
        ["requested_modalities", "missing_modalities", "backend_readiness", "decide_many_states"],
        {
            "TEXT": base_caps["TEXT"],
            "IMAGE": base_caps["IMAGE"],
            "VIDEO": base_caps["VIDEO"],
            "Any": Any,
        },
    )
    errors_ast = ex.load("src/errors.py", ["UntrainedDecisionError"], {})
    cascade_ns = {
        "Any": Any,
        "Backend": object,
        "QuestionSpec": Any,
        "UntrainedDecisionError": errors_ast["UntrainedDecisionError"],
        "FeedbackLimitError": ValueError,
        "features_matrix": None,
        "gate_verdict": risk_pure["gate_verdict"],
        "create_feedback_store": None,
        "decision_to_record": feedback["decision_to_record"],
        "group_records": None,
        "record_to_decision": feedback["record_to_decision"],
        "KIND_RISK": feedback["KIND_RISK"],
        **base_caps,
        **base_helpers,
    }
    cascade = ex.load(
        "src/backends/cascade.py",
        ["DEFAULT_THRESHOLD", "_decide_many", "CascadeBackend"],
        cascade_ns,
    )

    policy = ex.load(
        "api/server/policy.py",
        ["PolicyError", "validate_policy"],
        {
            "ValueError": ValueError,
            "MAX_RISK_BUDGET": 1.0,
            "MAX_COST_UNITS": 1.0,
            "MAX_COST_USD": 1.0,
            "MAX_LATENCY_MS": 5000.0,
        },
    )

    cal_temp = ex.load(
        "training/recipe/calibrate_temperature.py",
        ["accept_calibration"],
        {},
    )

    return {
        "q": q,
        "s": s,
        "protocol": protocol,
        "usage": usage,
        "risk": risk_pure,
        "conformal": conf,
        "benefit": benefit,
        "feedback": feedback,
        "cascade": cascade,
        "base_caps": base_caps,
        "UntrainedDecisionError": errors_ast["UntrainedDecisionError"],
        "policy": policy,
        "cal_temp": cal_temp,
        "signing": dict(vars(ref_signing)),
        "packs": dict(vars(ref_packs)),
        "Ed25519PrivateKey": Ed25519PrivateKey,
        "serialization": serialization,
    }


# --- Pure-Python counterparts for torch / numpy-bound reference functions ---
# Each cites the exact reference source lines it evaluates.


def hash_features_py(text: str, dim: int = 64) -> list[float]:
    # api/server/service.py:71-80 HashStateEncoder.encode (torch replaced by list math).
    vec = [0.0] * dim
    for token in text.lower().split():
        digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).hexdigest()
        vec[int(digest, 16) % dim] += 1.0
    norm = math.sqrt(sum(v * v for v in vec))
    return [v / norm for v in vec] if norm > 0.0 else vec


def spec_from_dict_local(q: dict[str, Any], data: dict[str, Any]) -> Any:
    return q["spec_from_dict"](data)


def softmax_py(values: list[float]) -> list[float]:
    top = max(values)
    exps = [math.exp(v - top) for v in values]
    total = sum(exps)
    return [e / total for e in exps]


def sigmoid_stable(z: float) -> float:
    # src/risk.py:118-122 and heads sigmoid semantics.
    if z >= 0.0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


def head_logits_py(spec_d: dict[str, Any], w: dict[str, Any], features: list[float]) -> list[float]:
    # src/decision_head/heads.py:87-88 (NoulHead.logits), 102-103 (ChoiceHead), 189-190 (ScoreHead).
    weight = w["weight"]
    dim = len(features)
    kind = spec_d["type"]
    bias = w["bias"]
    if kind == "noul":
        b = float(bias if not isinstance(bias, list) else bias[0])
        return [sum(float(weight[i]) * features[i] for i in range(dim)) + b]
    k = len(spec_d["options"]) if kind == "choice" else len(spec_d["levels"])
    out = []
    for row in range(k):
        base = row * dim
        out.append(sum(float(weight[base + j]) * features[j] for j in range(dim)) + float(bias[row]))
    return out


def head_forward_py(spec_d: dict[str, Any], w: dict[str, Any], features: list[float]) -> dict[str, Any]:
    # src/decision_head/heads.py:90-93, 42-52, 192-204 (temperature scaling + sigmoid/softmax).
    t = float(w.get("temperature", 1.0))
    raw = head_logits_py(spec_d, w, features)
    kind = spec_d["type"]
    if kind == "noul":
        p = sigmoid_stable(raw[0] / t)
        return {"type": "noul", "noul": p, "confidence": abs(2.0 * p - 1.0)}
    probs = softmax_py([x / t for x in raw])
    if kind == "choice":
        opts = list(spec_d["options"])
        probs_d = {opt: p for opt, p in zip(opts, probs)}
        best = max(opts, key=lambda o: probs_d[o])
        return {
            "type": "choice",
            "choice": best,
            "probabilities": probs_d,
            "confidence": max(probs_d.values()),
        }
    levels = list(spec_d["levels"])
    score = sum(i * p for i, p in enumerate(probs))
    return {
        "type": "score",
        "score": score,
        "probabilities": {lvl: p for lvl, p in zip(levels, probs)},
        "confidence": max(probs),
        "legend": levels,
    }


def risk_features_py(d: dict[str, Any]) -> list[float]:
    # src/risk.py:56-111 (decision_distribution + decision_features).
    if d["type"] == "noul":
        p = float(d["noul"])
        dist = [p, 1.0 - p]
    else:
        raw = d.get("probabilities") or {}
        dist = [float(v) for v in raw.values()] if raw else [float(d["confidence"])]
    total = sum(dist)
    if total > 0.0:
        dist = [v / total for v in dist]
    order = sorted(dist, reverse=True)
    confidence = order[0]
    if len(dist) > 1:
        entropy = -sum(v * math.log(min(max(v, 1e-12), 1.0)) for v in dist) / math.log(len(dist))
        margin = order[0] - order[1]
        log_odds_gap = math.log(max(order[0], 1e-12)) - math.log(max(order[1], 1e-12))
    else:
        entropy, margin, log_odds_gap = 0.0, 1.0, 0.0
    noul_logit = 0.0
    if d["type"] == "noul":
        pc = min(max(float(d["noul"]), 1e-12), 1.0 - 1e-12)
        noul_logit = math.log(pc / (1.0 - pc))
    return [confidence, entropy, margin, log_odds_gap, float(len(dist)), noul_logit]


def solve_linear_py(a: list[list[float]], b: list[float]) -> list[float]:
    n = len(b)
    m = [row[:] + [b[i]] for i, row in enumerate(a)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(m[r][col]))
        m[col], m[pivot] = m[pivot], m[col]
        div = m[col][col]
        for k in range(col, n + 1):
            m[col][k] /= div
        for r in range(n):
            if r == col:
                continue
            factor = m[r][col]
            for k in range(col, n + 1):
                m[r][k] -= factor * m[col][k]
    return [m[i][n] for i in range(n)]


def fit_logistic_py(
    features: list[list[float]],
    labels: list[float],
    c: float = 0.2,
    max_iter: int = 100,
    tol: float = 1e-8,
) -> tuple[list[float], float]:
    # src/risk.py:143-199 (fit_logistic IRLS on pure Python lists).
    rows = [list(r) for r in features]
    target = [float(y) for y in labels]
    nf = len(rows[0]) if rows else 6
    if len(rows) < 2 or len(set(target)) < 2:
        mean = sum(target) / len(target)
        p = min(max(mean, 1e-6), 1.0 - 1e-6)
        return [0.0] * nf, math.log(p / (1.0 - p))
    weights = [0.0] * nf
    bias = 0.0
    for _ in range(max_iter):
        probs = [sigmoid_stable(sum(r[j] * weights[j] for j in range(nf)) + bias) for r in rows]
        residual = [p - y for p, y in zip(probs, target)]
        grad = [weights[j] + c * sum(rows[i][j] * residual[i] for i in range(len(rows))) for j in range(nf)]
        grad.append(c * sum(residual))
        if max(abs(g) for g in grad) < tol:
            break
        scale = [min(max(p * (1.0 - p), 1e-12), 1e12) for p in probs]
        hessian = [[0.0] * (nf + 1) for _ in range(nf + 1)]
        for j in range(nf):
            for k in range(nf):
                dot = sum(rows[i][j] * rows[i][k] * scale[i] for i in range(len(rows)))
                eye = 1.0 if j == k else 0.0
                hessian[j][k] = eye + c * dot + (1e-8 if j == k else 0.0)
            cross = sum(rows[i][j] * scale[i] for i in range(len(rows)))
            hessian[j][nf] = c * cross
            hessian[nf][j] = c * cross
        hessian[nf][nf] = c * sum(scale) + 1e-8
        step = solve_linear_py(hessian, grad)
        for j in range(nf):
            weights[j] -= step[j]
        bias -= step[nf]
    return weights, bias


def temperature_grid_py(t_min: float = 1.0, t_max: float = 1000.0, steps: int = 200) -> list[float]:
    # training/recipe/calibrate_temperature.py:180-183 (log-uniform grid).
    lo, hi = math.log(t_min), math.log(t_max)
    grid = [math.exp(lo + i * (hi - lo) / (steps - 1)) for i in range(steps)]
    grid[0] = t_min
    grid[-1] = t_max
    return grid


def fit_temperature_py(
    spec_d: dict[str, Any],
    w: dict[str, Any],
    features: list[list[float]],
    labels: list[Any],
) -> float:
    # training/recipe/calibrate_temperature.py:186-197 (NLL grid search on raw logits).
    logits = [head_logits_py(spec_d, w, row) for row in features]
    kind = spec_d["type"]
    opts = spec_d.get("options", [])
    best_t, best_loss = 1.0, float("inf")
    for t in temperature_grid_py():
        losses = []
        for row, y in zip(logits, labels):
            scaled = [v / t for v in row]
            if kind == "noul":
                z = scaled[0]
                target = float(y)
                losses.append(max(z, 0.0) - z * target + math.log1p(math.exp(-abs(z))))
            else:
                idx = opts.index(y) if isinstance(y, str) else int(y)
                top = max(scaled)
                lse = top + math.log(sum(math.exp(v - top) for v in scaled))
                losses.append(lse - scaled[idx])
        loss = sum(losses) / len(losses)
        if loss < best_loss:
            best_t, best_loss = t, loss
    return best_t


def py_result_from_json(s: dict[str, Any], data: dict[str, Any]) -> Any:
    kind = data.get("type")
    if kind == "noul":
        return s["NoulResult"](noul=float(data["noul"]), confidence=float(data["confidence"]))
    if kind == "choice":
        return s["ChoiceResult"](
            choice=data["choice"],
            probabilities=dict(data["probabilities"]),
            confidence=float(data["confidence"]),
        )
    if kind == "score":
        return s["ScoreResult"](
            score=float(data["score"]),
            probabilities=dict(data["probabilities"]),
            confidence=float(data["confidence"]),
            legend=tuple(data["legend"]),
        )
    raise ValueError(f"unknown decision type {kind!r}")


def result_json(d: Any) -> dict[str, Any]:
    kind = d.type
    if kind == "noul":
        return {"type": "noul", "noul": float(d.noul), "confidence": float(d.confidence)}
    if kind == "choice":
        return {
            "type": "choice",
            "choice": d.choice,
            "probabilities": {k: float(v) for k, v in dict(d.probabilities).items()},
            "confidence": float(d.confidence),
        }
    return {
        "type": "score",
        "score": float(d.score),
        "probabilities": {k: float(v) for k, v in dict(d.probabilities).items()},
        "confidence": float(d.confidence),
        "legend": list(d.legend),
    }


def make_weights(questions: dict[str, Any], dim: int, seed: int) -> dict[str, Any]:
    rng = random.Random(seed)
    out: dict[str, Any] = {}
    for name, spec in questions.items():
        kind = spec["type"]
        k = 1 if kind == "noul" else (len(spec["options"]) if kind == "choice" else len(spec["levels"]))
        out[name] = {
            "weight": [round(rng.uniform(-0.8, 0.8), 4) for _ in range(k * dim)],
            "bias": round(rng.uniform(-0.4, 0.4), 4) if kind == "noul" else [round(rng.uniform(-0.4, 0.4), 4) for _ in range(k)],
            "temperature": round(rng.choice([0.7, 1.0, 1.4, 2.2]), 4),
        }
    return out


def load_reference_checkpoint_fixture(path: Path) -> tuple[dict[str, Any], dict[str, list[float]]]:
    """Read pack_v0.8.0.pt metadata + f32 tensors via stdlib zipfile/pickle/struct."""
    z = zipfile.ZipFile(path)
    names = z.namelist()
    pkl_name = next(n for n in names if n.endswith("data.pkl"))
    prefix = pkl_name[: -len("data.pkl")]

    def rebuild(storage: Any, off: int, size: tuple[int, ...], stride: tuple[int, ...], *args: Any) -> tuple[Any, ...]:
        return ("tensor", storage[1], off, list(size))

    class Loader(pickle.Unpickler):
        def find_class(self, module: str, name: str) -> Any:
            if name == "_rebuild_tensor_v2":
                return rebuild
            if name == "OrderedDict":
                return collections.OrderedDict
            if name == "FloatStorage":
                return "FloatStorage"
            raise ValueError(f"unexpected pickle global {module}.{name}")

        def persistent_load(self, pid: Any) -> tuple[str, str]:
            return ("storage", str(pid[2]))

    payload = Loader(io.BytesIO(z.read(pkl_name))).load()
    tensors: dict[str, list[float]] = {}
    for key, meta in payload["state_dict"].items():
        _, storage_id, offset, shape = meta
        count = 1
        for s in shape:
            count *= int(s)
        raw = z.read(f"{prefix}data/{storage_id}")
        flat = list(struct.unpack("<" + "f" * (len(raw) // 4), raw))
        tensors[key] = flat[offset : offset + count]
    return payload, tensors


def make_case(case_id: str, kind: str, input_data: Any, expected: Any, req_ref: str, test_ref: str) -> dict[str, Any]:
    return {
        "id": case_id,
        "req_ref": req_ref,
        "test_ref": test_ref,
        "kind": kind,
        "input": input_data,
        "expected": expected,
    }


def ok(value: Any) -> dict[str, Any]:
    return {"ok": value}


def err(code: str | None, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    return {"err": {"code": code, "extra": extra}}


def generate() -> dict[str, Any]:
    ref = build_reference_namespace()
    q = ref["q"]
    s = ref["s"]
    proto = ref["protocol"]
    usage_ref = ref["usage"]
    conf = ref["conformal"]
    ben = ref["benefit"]
    fb = ref["feedback"]
    risk_ref = ref["risk"]
    cases: list[dict[str, Any]] = []

    # Shared question sets (order preserved intentionally).
    qs_full = {
        "urgent": {"type": "noul", "instructions": "Is this urgent?", "criteria": ["Needs immediate action", "Can wait"]},
        "team": {
            "type": "choice",
            "instructions": "Which team should handle it?",
            "options": ["billing", "technical", "sales"],
            "criteria": {"billing": "Invoices and refunds", "technical": "Bugs and outages"},
        },
        "severity": {
            "type": "score",
            "instructions": "How severe is it?",
            "levels": ["low", "medium", "high"],
            "criteria": None,
        },
    }
    qs_plain = {
        "yesno": {"type": "noul", "instructions": "Is it good?", "criteria": None},
        "pick": {"type": "choice", "instructions": "Pick one", "options": ["alpha", "beta"], "criteria": None},
        "rank": {"type": "score", "instructions": "Rate", "levels": ["l1", "l2", "l3", "l4"], "criteria": ["bad", "ok", "good", "great"]},
    }
    qs_unicode = {
        "route": {
            "type": "choice",
            "instructions": "选择团队: billing?",
            "options": ["账单", "技术", "销售"],
            "criteria": {"账单": "发票: 退款", "技术": "故障 / 报错"},
        },
        "mood": {"type": "noul", "instructions": "客户满意吗？", "criteria": ["满意", "不满意"]},
    }

    # 1) prompt_signature (6 cases) — AST-extracted reference functions.
    for idx, (state, specs, option_query) in enumerate([
        ("Customer says: invoice is wrong\nSecond line with  spaces", qs_full, {"question": "team", "option": "billing"}),
        ("  leading and trailing  \n", qs_plain, {"question": "pick", "option": "beta"}),
        ("Очень срочно: счёт неправильный", qs_unicode, {"question": "route", "option": "技术"}),
        ("", qs_full, None),
        ("tab\tand unicode café 東京", qs_unicode, {"question": "route", "option": "销售"}),
        ("reorder keys check", qs_plain, None),
    ]):
        spec_objs = {k: spec_from_dict_local(q, v) for k, v in specs.items()}
        opt_prompt = None
        if option_query is not None:
            opt_prompt = q["build_option_prompt"](spec_objs[option_query["question"]], option_query["option"])
        value = {
            "prompts": {name: q["build_prompt"](state, sp) for name, sp in spec_objs.items()},
            "spec_to_dict": {name: q["spec_to_dict"](sp) for name, sp in spec_objs.items()},
            "signature": q["questions_signature"](spec_objs),
            "template_signature": q["template_signature"](spec_objs),
            "option_prompt": opt_prompt,
        }
        cases.append(make_case(
            f"prompt_signature/basic_{idx}", "prompt_signature",
            {"state": state, "specs": specs, "option_query": option_query},
            ok(value), "REQ-COMPAT-GOLDEN-1", "TEST-GOLDEN-PARITY-1",
        ))

    # 2) hash_encode (4 cases).
    for idx, texts in enumerate([
        ["hello world", "Hello   World", "", "  \t\n "],
        ["ÄÖÜ Café", "Straße İSTANBUL", "one one two"],
        ["a\u00a0b\u3000c\x1cd", "ΟΣ", "ОΣΑ"],
        ["bug crash error", "refund invoice payment", "feature request question"],
    ]):
        rows = [hash_features_py(t, 64) for t in texts]
        cases.append(make_case(
            f"hash_encode/batch_{idx}", "hash_encode",
            {"dim": 64, "texts": texts},
            ok({"features": rows, "feature_dim": 64}),
            "REQ-COMPAT-GOLDEN-1", "TEST-GOLDEN-PARITY-1",
        ))

    # 3) decide (6 cases): heads direct, saved checkpoint via DecisionService, DecisionEngine.
    states_dec = [
        ("Payment was charged twice and invoice is wrong", qs_full),
        ("Server is down and every request times out!", qs_full),
        ("  \nCustomer asks a simple question about beta\n", qs_plain),
        ("Нужна помощь с оплатой счета срочно", qs_unicode),
    ]
    for idx, (state, specs) in enumerate(states_dec):
        weights = make_weights(specs, 64, seed=100 + idx)
        expected_dec = {
            name: head_forward_py(specs[name], weights[name], hash_features_py(q["build_prompt"](state, spec_from_dict_local(q, specs[name])), 64))
            for name in specs
        }
        cases.append(make_case(
            f"decide/heads_{idx}", "decide",
            {"mode": "heads", "state": state, "specs": specs, "weights": weights},
            ok({"decisions": expected_dec}),
            "REQ-COMPAT-GOLDEN-1", "TEST-GOLDEN-PARITY-1",
        ))

    for idx, (state, specs) in enumerate([(states_dec[0][0], qs_full), (states_dec[1][0], qs_full)]):
        weights = make_weights(specs, 64, seed=200 + idx)
        expected_dec = {
            name: head_forward_py(specs[name], weights[name], hash_features_py(q["build_prompt"](state, spec_from_dict_local(q, specs[name])), 64))
            for name in specs
        }
        cases.append(make_case(
            f"decide/service_checkpoint_{idx}", "decide",
            {"mode": "service_checkpoint", "state": state, "specs": specs, "weights": weights},
            ok({"decisions": expected_dec}),
            "REQ-COMPAT-GOLDEN-1", "TEST-GOLDEN-PARITY-1",
        ))

    # DecisionEngine with trained checkpoint + abstain policy (3 cases).
    for idx, (state, specs, pol) in enumerate([
        (states_dec[0][0], qs_full, None),
        (states_dec[1][0], qs_full, {"mode": "abstain"}),
        (states_dec[2][0], qs_plain, {"mode": "abstain"}),
    ]):
        weights = make_weights(specs, 64, seed=300 + idx)
        decisions = {
            name: head_forward_py(specs[name], weights[name], hash_features_py(q["build_prompt"](state, spec_from_dict_local(q, specs[name])), 64))
            for name in specs
        }
        abst_conf = 0.6
        if pol is not None and pol["mode"] == "abstain":
            abstentions = {name: "confidence" for name, d in decisions.items() if d["confidence"] < abst_conf}
        else:
            abstentions = {}
        abstained = sorted(abstentions.keys())
        cases.append(make_case(
            f"decide/engine_checkpoint_{idx}", "decide",
            {"mode": "engine_checkpoint", "state": state, "specs": specs, "weights": weights, "policy": pol},
            ok({
                "decisions": decisions,
                "usage_trained": True,
                "usage_questions": len(specs),
                "usage_route": "local",
                "usage_cost_units": 0.0,
                "usage_cost_usd": 0.0,
                "abstained": abstained,
                "abstentions": abstentions,
            }),
            "REQ-COMPAT-GOLDEN-1", "TEST-GOLDEN-PARITY-1",
        ))

    # 4) decide_many (4 cases).
    for idx, (states, specs, use_engine) in enumerate([
        (["payment failed twice", "app works great"], qs_full, False),
        (["outage in production", "refund invoice #123", "need sales contact"], qs_full, True),
        (["short text", "a longer text with several tokens here"], qs_plain, False),
        (["", "whitespace   only"], qs_plain, True),
    ]):
        weights = make_weights(specs, 64, seed=400 + idx)
        rows_expected = []
        for st in states:
            row = {}
            for name, sp_d in specs.items():
                prompt = q["build_prompt"](st, spec_from_dict_local(q, sp_d))
                row[name] = head_forward_py(sp_d, weights[name], hash_features_py(prompt, 64))
            rows_expected.append(row)
        cases.append(make_case(
            f"decide_many/batch_{idx}", "decide_many",
            {"states": states, "specs": specs, "weights": weights, "use_engine": use_engine},
            ok({"results": rows_expected}),
            "REQ-COMPAT-GOLDEN-1", "TEST-GOLDEN-PARITY-1",
        ))

    # 5) protocol (12 cases) — SystemOne result/answer/request + server usage strip.
    noul_d = {"type": "noul", "noul": 0.82, "confidence": 0.64}
    choice_d = {
        "type": "choice",
        "choice": "billing",
        "probabilities": {"billing": 0.6, "technical": 0.25, "sales": 0.15},
        "confidence": 0.6,
    }
    score_d = {
        "type": "score",
        "score": 1.2,
        "probabilities": {"low": 0.2, "medium": 0.6, "high": 0.2},
        "confidence": 0.6,
        "legend": ["low", "medium", "high"],
    }
    for idx, rd in enumerate([noul_d, choice_d, score_d]):
        cases.append(make_case(
            f"protocol/result_to_answer_{idx}", "protocol",
            {"op": "result_to_answer", "value": rd},
            ok(proto["result_to_answer"](py_result_from_json(s, rd))),
            "REQ-COMPAT-GOLDEN-1", "TEST-GOLDEN-PARITY-1",
        ))
    answers_ok = [
        {"type": "noul", "probability": 0.73},
        {"type": "noul", "probability": "0.25", "confidence": 0.5},
        {"type": "choice", "choice": "a", "probabilities": {"a": 0.5001, "b": 0.4999}},
        {"type": "score", "score": 0.8, "probabilities": {"x": 0.4, "y": 0.6}, "legend": ["x", "y"], "confidence": 0.6},
    ]
    for idx, ans in enumerate(answers_ok):
        parsed = proto["answer_to_result"](ans)
        cases.append(make_case(
            f"protocol/answer_to_result_{idx}", "protocol",
            {"op": "answer_to_result", "value": ans},
            ok(result_json(parsed)),
            "REQ-COMPAT-GOLDEN-1", "TEST-GOLDEN-PARITY-1",
        ))
    for idx, sp_d in enumerate([qs_full["urgent"], qs_full["team"], qs_full["severity"], qs_unicode["route"]]):
        cases.append(make_case(
            f"protocol/spec_to_request_{idx}", "protocol",
            {"op": "spec_to_request", "value": sp_d},
            ok(proto["spec_to_request"](spec_from_dict_local(q, sp_d))),
            "REQ-COMPAT-GOLDEN-1", "TEST-GOLDEN-PARITY-1",
        ))
    raw_usages = [
        {"trained": True, "escalated": 2, "route": "remote", "latency_ms": 99, "cost_usd": 5.0, "fallback": {"escalated": 1, "route": "x", "abstained": ["a"]}},
        {"trained": False, "escalated": 0, "abstentions": {"a": "confidence"}, "extra": 1},
    ]
    for idx, ru in enumerate(raw_usages):
        cases.append(make_case(
            f"protocol/strip_server_usage_{idx}", "protocol",
            {"op": "strip_server_usage", "value": ru},
            ok(usage_ref["strip_server_usage"](ru)),
            "REQ-COMPAT-GOLDEN-1", "TEST-GOLDEN-PARITY-1",
        ))

    # 6) cascade (12 cases): threshold decide/decide_many via AST CascadeBackend, benefit, conformal.
    def fixed_d(kind: str, conf_v: float) -> dict[str, Any]:
        if kind == "noul":
            p = 0.5 + conf_v / 2.0
            return {"type": "noul", "noul": p, "confidence": conf_v}
        if kind == "choice":
            return {
                "type": "choice",
                "choice": "billing",
                "probabilities": {"billing": conf_v, "technical": (1.0 - conf_v) / 2, "sales": (1.0 - conf_v) / 2},
                "confidence": conf_v,
            }
        return {
            "type": "score",
            "score": 0.7,
            "probabilities": {"low": (1.0 - conf_v) / 2, "medium": conf_v, "high": (1.0 - conf_v) / 2},
            "confidence": conf_v,
            "legend": ["low", "medium", "high"],
        }

    class PyMockBackend:
        def __init__(self, cfg: dict[str, Any]):
            self.name = cfg["name"]
            self.capabilities = ref["base_caps"]["Capabilities"](
                modalities=frozenset(cfg["modalities"]), accepts_feedback=False
            )
            self.cfg = cfg
            if cfg.get("untrained_policy") is not None:
                self.engine = SimpleNamespace(untrained_policy=cfg["untrained_policy"])

        def _filtered(self, questions: dict[str, Any]) -> dict[str, Any]:
            return {
                k: py_result_from_json(s, self.cfg["decisions"][k])
                for k in questions
                if k in self.cfg["decisions"]
            }

        def decide(self, state: str, questions: dict[str, Any], images: Any = None, videos: Any = None, media_kwargs: Any = None) -> Any:
            if self.cfg.get("untrained_error"):
                raise ref["UntrainedDecisionError"]("mock_sig", None)
            return ref["base_caps"]["BackendResult"](
                decisions=self._filtered(questions), usage=dict(self.cfg["usage"])
            )

        def decide_many(self, states: list[str], questions: dict[str, Any], images: Any = None, videos: Any = None, media_kwargs: Any = None) -> list[Any]:
            return [self.decide(st, questions, images=images, videos=videos, media_kwargs=media_kwargs) for st in states]

        def readiness(self) -> dict[str, Any]:
            return {"ready": True}

        def close(self) -> None:
            return None

    cascade_inputs = [
        {
            "op": "threshold_decide", "threshold": 0.6, "state": "s1", "images": [],
            "specs": qs_full,
            "primary": {"name": "local", "modalities": ["text"], "usage": {"trained": True}, "decisions": {"urgent": fixed_d("noul", 0.9), "team": fixed_d("choice", 0.45), "severity": fixed_d("score", 0.8)}},
            "fallback": {"name": "remote", "modalities": ["text", "image"], "usage": {"model": "remote-v1"}, "decisions": {"urgent": fixed_d("noul", 0.99), "team": fixed_d("choice", 0.92), "severity": fixed_d("score", 0.95)}},
        },
        {
            "op": "threshold_decide", "threshold": 0.6, "state": "s2", "images": [],
            "specs": qs_full,
            "primary": {"name": "local", "modalities": ["text"], "usage": {"trained": True}, "decisions": {"urgent": fixed_d("noul", 0.95), "team": fixed_d("choice", 0.7), "severity": fixed_d("score", 0.8)}},
            "fallback": {"name": "remote", "modalities": ["text"], "usage": {"model": "remote-v1"}, "decisions": {"urgent": fixed_d("noul", 0.99), "team": fixed_d("choice", 0.99), "severity": fixed_d("score", 0.99)}},
        },
        {
            "op": "threshold_decide", "threshold": 0.6, "state": "screenshot attached", "images": ["img_1.png"],
            "specs": qs_full,
            "primary": {"name": "local", "modalities": ["text"], "usage": {"trained": True}, "decisions": {"urgent": fixed_d("noul", 0.95), "team": fixed_d("choice", 0.7), "severity": fixed_d("score", 0.8)}},
            "fallback": {"name": "remote", "modalities": ["text", "image"], "usage": {"model": "vision"}, "decisions": {"urgent": fixed_d("noul", 0.99), "team": fixed_d("choice", 0.99), "severity": fixed_d("score", 0.99)}},
        },
        {
            "op": "threshold_decide", "threshold": 0.6, "state": "untrained fallback", "images": [],
            "specs": qs_plain,
            "primary": {"name": "local", "modalities": ["text"], "usage": {"trained": False}, "untrained_error": True, "untrained_policy": "fallback", "decisions": {"yesno": fixed_d("noul", 0.5), "pick": fixed_d("choice", 0.5), "rank": fixed_d("score", 0.5)}},
            "fallback": {"name": "remote", "modalities": ["text"], "usage": {"model": "remote"}, "decisions": {"yesno": fixed_d("noul", 0.88), "pick": fixed_d("choice", 0.77), "rank": fixed_d("score", 0.91)}},
        },
    ]
    for idx, cin in enumerate(cascade_inputs):
        primary_py = PyMockBackend(cin["primary"])
        fallback_py = PyMockBackend(cin["fallback"])
        cb = ref["cascade"]["CascadeBackend"](primary_py, fallback_py, cin["threshold"])
        specs_obj = {k: spec_from_dict_local(q, v) for k, v in cin["specs"].items()}
        images = cin["images"] or None
        res = cb.decide(cin["state"], specs_obj, images=images)
        cases.append(make_case(
            f"cascade/threshold_decide_{idx}", "cascade", cin,
            ok({"decisions": {k: result_json(v) for k, v in res.decisions.items()}, "usage": res.usage}),
            "REQ-COMPAT-GOLDEN-1", "TEST-GOLDEN-PARITY-1",
        ))

    for idx, states_c in enumerate([["s1", "s2"], ["s3", "s4", "s5"], []]):
        cin = {
            "op": "threshold_decide_many", "threshold": 0.65, "states": states_c, "images": [],
            "specs": qs_plain,
            "primary": {"name": "local", "modalities": ["text"], "usage": {"trained": True}, "decisions": {"yesno": fixed_d("noul", 0.5), "pick": fixed_d("choice", 0.9), "rank": fixed_d("score", 0.7)}},
            "fallback": {"name": "remote", "modalities": ["text"], "usage": {"model": "remote"}, "decisions": {"yesno": fixed_d("noul", 0.97), "pick": fixed_d("choice", 0.95), "rank": fixed_d("score", 0.99)}},
        }
        cb = ref["cascade"]["CascadeBackend"](PyMockBackend(cin["primary"]), PyMockBackend(cin["fallback"]), cin["threshold"])
        specs_obj = {k: spec_from_dict_local(q, v) for k, v in cin["specs"].items()}
        res_list = cb.decide_many(states_c, specs_obj)
        cases.append(make_case(
            f"cascade/threshold_many_{idx}", "cascade", cin,
            ok([{"decisions": {k: result_json(v) for k, v in r.decisions.items()}, "usage": r.usage} for r in res_list]),
            "REQ-COMPAT-GOLDEN-1", "TEST-GOLDEN-PARITY-1",
        ))

    # Benefit policy pure functions from reference benefit.py AST.
    for idx, params in enumerate([
        {"q": 0.88, "c": 0.05, "d": 1.0, "confidence": 0.72, "propensity": 1.0, "prior": 0.88, "weight": 50.0, "weight_sum": 10.0, "weighted_correct": 6.0},
        {"q": 0.82, "c": 0.1, "d": 2.0, "confidence": 0.75, "propensity": 0.05, "prior": 0.82, "weight": 20.0, "weight_sum": 5.0, "weighted_correct": 3.5},
    ]):
        qv, cv, dv, pconf = params["q"], params["c"], params["d"], params["confidence"]
        bval = {
            "threshold": qv - cv / (1.0 + dv),
            "gain": (qv - pconf) - cv / (1.0 + dv),
            "explore_weight": ben["explore_weight"](params["propensity"]),
            "shrink_accuracy": ben["shrink_accuracy"](params["prior"], params["weight"], params["weight_sum"], params["weighted_correct"]),
        }
        bval["escalate"] = bval["gain"] > 0.0
        cases.append(make_case(
            f"cascade/benefit_policy_{idx}", "cascade",
            {"op": "benefit_policy", **params},
            ok(bval), "REQ-COMPAT-GOLDEN-1", "TEST-GOLDEN-PARITY-1",
        ))

    # Conformal cascade escalation policy (reference src/backends/conformal.py:66-70).
    risk_w = [0.3, 0.4, -0.5, 0.2, 0.05, 0.1]
    risk_b = -0.6
    for idx, (gate, dec, fb_thr) in enumerate([
        ({"accepted": True, "worse": []}, fixed_d("choice", 0.4), 0.6),
        ({"accepted": True, "worse": []}, fixed_d("choice", 0.95), 0.6),
        ({"accepted": False, "worse": ["ece"]}, fixed_d("noul", 0.9), 0.85),
        ({"accepted": False, "worse": ["ece"]}, fixed_d("noul", 0.95), 0.85),
    ]):
        cert = {
            "schema_version": "1",
            "method": conf["METHOD"],
            "alpha": 0.05,
            "delta": 0.1,
            "threshold": 0.3,
            "coverage": 0.8,
            "gate": gate,
        }
        feats = risk_features_py(dec)
        perr = risk_ref["_sigmoid"](sum(w * f for w, f in zip(risk_w, feats)) + risk_b)
        gate_rejected = not risk_ref["gate_verdict"](gate, 0.0)[0]
        escalate = (dec["confidence"] < fb_thr) if gate_rejected else (perr > cert["threshold"])
        cases.append(make_case(
            f"cascade/conformal_escalate_{idx}", "cascade",
            {"op": "conformal_escalate", "certificate": cert, "risk_model": {"weights": risk_w, "bias": risk_b}, "fallback_threshold": fb_thr, "decision": dec, "question": "team"},
            ok({"escalate": escalate, "gate_rejected": gate_rejected, "predict_error": perr}),
            "REQ-COMPAT-GOLDEN-1", "TEST-GOLDEN-PARITY-1",
        ))

    # 7) feedback (7 cases) — AST functions from src/feedback_store.py + benefit.py.
    fb_cases = [
        ("check_record", {"record": {"kind": "risk", "question": "urgent", "correct": True}, "expected_kind": ""}, lambda x: fb["check_record"](x)),
        ("check_record", {"record": {"kind": "benefit", "question": "team", "correct": False, "v": 99}, "expected_kind": "benefit"}, lambda x: fb["check_record"](x)),
        ("decision_to_record", {"decision": choice_d}, None),
        ("decision_to_record", {"decision": score_d}, None),
        ("record_to_decision", {"record": {"type": "noul", "noul": 0.77, "confidence": 0.54}}, None),
        ("record_to_decision", {"record": {"type": "choice", "choice": "billing", "probabilities": {"billing": 0.7, "technical": 0.3}, "confidence": 0.7}}, None),
        ("predicted_probability", {"decision": noul_d}, None),
    ]
    for idx, (op, payload, fn) in enumerate(fb_cases):
        inp = {"op": op, **payload}
        if op == "check_record":
            val = fb["check_record"](payload["record"])
        elif op == "decision_to_record":
            val = fb["decision_to_record"](py_result_from_json(s, payload["decision"]))
        elif op == "record_to_decision":
            val = result_json(fb["record_to_decision"](payload["record"]))
        else:
            val = fb["predicted_probability"](py_result_from_json(s, payload["decision"]))
        cases.append(make_case(
            f"feedback/{op}_{idx}", "feedback", inp, ok(val),
            "REQ-COMPAT-GOLDEN-1", "TEST-GOLDEN-PARITY-1",
        ))
    # benefit fingerprint + predicted_probability on choice.
    cases.append(make_case(
        "feedback/benefit_fingerprint_7", "feedback",
        {"op": "benefit_fingerprint", "decision": score_d},
        ok(list(ben["decision_fingerprint"](py_result_from_json(s, score_d)))),
        "REQ-COMPAT-GOLDEN-1", "TEST-GOLDEN-PARITY-1",
    ))

    # 8) pack (8 cases): parse_source, canonical_payload, sign/verify signature, verify_manifest files, fixture .pt.
    for idx, src in enumerate(["owner/repo", "slavabars/decision-cascade@v1.2.3", "org-name/pack_1@release/2026.01"]):
        ps = ref["packs"]["parse_source"](src)
        cases.append(make_case(
            f"pack/parse_source_{idx}", "pack", {"op": "parse_source", "value": src},
            ok({"repo": ps.repo, "revision": ps.revision}),
            "REQ-COMPAT-PACK-3", "TEST-GOLDEN-PACK-1",
        ))

    unsigned_manifest = {
        "schema_version": "1",
        "name": "parity-demo",
        "packs": [{"name": "demo_pack", "files": {"metadata.json": {"sha256": "a" * 64}}}],
        "metadata": {"owner": "gsc", "version": 3},
    }
    payload_hex = ref["signing"]["canonical_payload"](unsigned_manifest).hex()
    cases.append(make_case(
        "pack/canonical_payload_0", "pack", {"op": "canonical_payload", "manifest": unsigned_manifest},
        ok({"canonical_hex": payload_hex}),
        "REQ-COMPAT-PACK-3", "TEST-GOLDEN-PACK-1",
    ))

    seed_bytes = bytes(range(32))
    ed_priv = ref["Ed25519PrivateKey"].from_private_bytes(seed_bytes)
    pub_b64 = ref["signing"]["public_key_text"](ed_priv.public_key())
    kid = ref["signing"]["key_id"](ed_priv.public_key())
    signed = ref["signing"]["sign_manifest"](unsigned_manifest, ed_priv)
    verified_kid = ref["signing"]["verify_manifest_signature"](
        signed, keys={kid: ed_priv.public_key()}, require=True
    )
    cases.append(make_case(
        "pack/sign_manifest_0", "pack",
        {"op": "sign_manifest", "manifest": unsigned_manifest, "private_seed_hex": seed_bytes.hex(), "public_key_b64": pub_b64},
        ok({"signed": signed, "verified_key_id": verified_kid, "key_id": kid}),
        "REQ-COMPAT-PACK-3", "TEST-GOLDEN-PACK-1",
    ))

    # verify_manifest on real directory trees (reference packs_hub.verify_manifest).
    body_meta = b'{"dim": 64, "encoder": "hash"}\n'
    body_weights = b"deterministic weights payload bytes\x00\x01\x02\n"
    good_files = {
        "packs/demo_pack/metadata.json": base64.b64encode(body_meta).decode("ascii"),
        "packs/demo_pack/heads.bin": base64.b64encode(body_weights).decode("ascii"),
    }
    files_manifest = {
        "schema_version": "1",
        "packs": [
            {
                "name": "demo_pack",
                "files": {
                    "metadata.json": {"sha256": hashlib.sha256(body_meta).hexdigest()},
                    "heads.bin": {"sha256": hashlib.sha256(body_weights).hexdigest()},
                },
            }
        ],
    }

    def run_py_verify(manifest_obj: dict[str, Any], files_map: dict[str, str], require_sig: bool) -> dict[str, Any]:
        with tempfile.TemporaryDirectory(prefix="gsc-golden-pack-") as td:
            root = Path(td)
            (root / "manifest.json").write_text(json.dumps(manifest_obj), encoding="utf-8")
            for rel, content in files_map.items():
                fp = root / rel
                fp.parent.mkdir(parents=True, exist_ok=True)
                fp.write_bytes(base64.b64decode(content))
            try:
                m = ref["packs"]["verify_manifest"](root, require_signature=require_sig)
                return ok({"schema_version": m["schema_version"], "pack_names": [p["name"] for p in m["packs"]]})
            except RuntimeError:
                return err("REQUEST_INVALID")

    cases.append(make_case(
        "pack/verify_manifest_valid_0", "pack",
        {"op": "verify_manifest_files", "files": good_files, "manifest": files_manifest, "require_signature": False},
        run_py_verify(files_manifest, good_files, False),
        "REQ-COMPAT-PACK-3", "TEST-GOLDEN-PACK-1",
    ))
    bad_manifest = json.loads(json.dumps(files_manifest))
    bad_manifest["packs"][0]["files"]["heads.bin"]["sha256"] = "0" * 64
    cases.append(make_case(
        "pack/verify_manifest_sha_mismatch_1", "pack",
        {"op": "verify_manifest_files", "files": good_files, "manifest": bad_manifest, "require_signature": False},
        run_py_verify(bad_manifest, good_files, False),
        "REQ-COMPAT-PACK-3", "TEST-GOLDEN-PACK-1",
    ))
    cases.append(make_case(
        "pack/verify_manifest_unsigned_required_2", "pack",
        {"op": "verify_manifest_files", "files": good_files, "manifest": files_manifest, "require_signature": True},
        run_py_verify(files_manifest, good_files, True),
        "REQ-COMPAT-PACK-3", "TEST-GOLDEN-PACK-1",
    ))

    fixture_path = REF_ROOT / "tests" / "fixtures" / "pack_v0.8.0.pt"
    if not fixture_path.is_file():
        raise SystemExit(f"reference pack fixture missing: {fixture_path}")
    payload, tensors = load_reference_checkpoint_fixture(fixture_path)
    fixture_questions = payload["questions"]
    fixture_features = {
        "urgent": [0.25, -0.4, 0.1, 0.7, -0.3, 0.15, 0.05, -0.2],
        "team": [-0.1, 0.3, 0.5, -0.2, 0.4, 0.1, -0.6, 0.25],
        "severity": [0.6, 0.1, -0.3, 0.2, 0.05, -0.45, 0.35, 0.15],
    }
    temp_map = payload.get("temperature") or {}
    fixture_decisions = {}
    for qname, spec_d in fixture_questions.items():
        kind = spec_d["type"]
        k = 1 if kind == "noul" else (len(spec_d["options"]) if kind == "choice" else len(spec_d["levels"]))
        w_spec = {
            "weight": tensors[f"{qname}.linear.weight"],
            "bias": tensors[f"{qname}.linear.bias"],
            "temperature": float(temp_map.get(qname, 1.0)),
        }
        assert len(w_spec["weight"]) == k * int(payload["dim"])
        fixture_decisions[qname] = head_forward_py(spec_d, w_spec, fixture_features[qname])
    cases.append(make_case(
        "pack/reference_pack_v080_4", "pack",
        {"op": "reference_checkpoint", "path": "tests/fixtures/pack_v0.8.0.pt", "dim": int(payload["dim"]), "features": fixture_features},
        ok({"dim": int(payload["dim"]), "choice_head": payload["choice_head"], "decisions": fixture_decisions}),
        "REQ-COMPAT-PACK-3", "TEST-GOLDEN-PACK-1",
    ))

    # 9) train_calibrate (8 cases): fit_temperature, accept_calibration, IRLS risk fit, conformal helpers.
    cal_noul_w = {
        "weight": [round(x * 0.35, 4) for x in hash_features_py("billing refund invoice tax", 64)],
        "bias": -0.2,
        "temperature": 1.0,
    }
    cal_rng = random.Random(777)
    noul_features = [hash_features_py(t, 64) for t in [
        "refund invoice charge", "billing error payment", "weather sunny today", "invoice tax bill",
        "payment receipt money", "nice weather park walk", "refund money back", "billing subscription fee",
    ]]
    noul_labels = [1, 1, 0, 1, 1, 0, 1, 1]
    cases.append(make_case(
        "train_calibrate/temperature_noul_0", "train_calibrate",
        {"op": "temperature", "spec": qs_plain["yesno"], "head": cal_noul_w, "features": noul_features, "labels": noul_labels},
        ok({"temperature": fit_temperature_py(qs_plain["yesno"], cal_noul_w, noul_features, noul_labels)}),
        "REQ-COMPAT-GOLDEN-1", "TEST-GOLDEN-PARITY-1",
    ))
    choice_w = {
        "weight": [round(cal_rng.uniform(-0.5, 0.5), 4) for _ in range(2 * 64)],
        "bias": [0.1, -0.1],
        "temperature": 1.0,
    }
    choice_features = [hash_features_py(f"sample text token {i} group {i % 2}", 64) for i in range(16)]
    choice_labels = ["alpha" if i % 3 != 0 else "beta" for i in range(16)]
    cases.append(make_case(
        "train_calibrate/temperature_choice_1", "train_calibrate",
        {"op": "temperature", "spec": qs_plain["pick"], "head": choice_w, "features": choice_features, "labels": choice_labels},
        ok({"temperature": fit_temperature_py(qs_plain["pick"], choice_w, choice_features, choice_labels)}),
        "REQ-COMPAT-GOLDEN-1", "TEST-GOLDEN-PARITY-1",
    ))
    score_w = {
        "weight": [round(cal_rng.uniform(-0.4, 0.4), 4) for _ in range(4 * 64)],
        "bias": [0.0, 0.1, -0.1, 0.05],
        "temperature": 1.0,
    }
    score_labels = [i % 4 for i in range(24)]
    score_features = [hash_features_py(f"level sample {i} word group {i % 4}", 64) for i in range(24)]
    cases.append(make_case(
        "train_calibrate/temperature_score_2", "train_calibrate",
        {"op": "temperature", "spec": qs_plain["rank"], "head": score_w, "features": score_features, "labels": score_labels},
        ok({"temperature": fit_temperature_py(qs_plain["rank"], score_w, score_features, score_labels)}),
        "REQ-COMPAT-GOLDEN-1", "TEST-GOLDEN-PARITY-1",
    ))

    for idx, (before, after) in enumerate([
        ({"ece": 0.21, "brier": 0.31}, {"ece": 0.12, "brier": 0.25}),
        ({"ece": 0.21, "brier": 0.31}, {"ece": 0.25, "brier": 0.22}),
        ({"ece": 0.20, "brier": 0.30}, {"ece": 0.15, "brier": 0.32}),
    ]):
        cases.append(make_case(
            f"train_calibrate/accept_calibration_{idx}", "train_calibrate",
            {"op": "accept_calibration", "before": before, "after": after},
            ok({"accept": ref["cal_temp"]["accept_calibration"](before, after)}),
            "REQ-COMPAT-GOLDEN-1", "TEST-GOLDEN-PARITY-1",
        ))

    risk_fit_rows = [
        risk_features_py(d) for d in [
            fixed_d("noul", 0.95), fixed_d("noul", 0.52), fixed_d("noul", 0.8), fixed_d("choice", 0.55),
            fixed_d("choice", 0.92), fixed_d("score", 0.51), fixed_d("score", 0.85), fixed_d("noul", 0.62),
        ]
    ]
    for idx, err_labels in enumerate([
        [0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0],
        [0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0],
    ]):
        w_fit, b_fit = fit_logistic_py(risk_fit_rows, err_labels, c=0.2, max_iter=100, tol=1e-8)
        cases.append(make_case(
            f"train_calibrate/risk_fit_irls_{idx}", "train_calibrate",
            {"op": "risk_fit", "features": risk_fit_rows, "labels": err_labels, "c": 0.2, "max_iter": 100, "tol": 1e-8},
            ok({"weights": w_fit, "bias": b_fit}),
            "REQ-COMPAT-GOLDEN-1", "TEST-GOLDEN-PARITY-1",
        ))

    cases.append(make_case(
        "train_calibrate/conformal_min_certifiable_n_6", "train_calibrate",
        {"op": "min_certifiable_n", "alpha": 0.05, "delta": 0.1},
        ok({"n": conf["min_certifiable_n"](0.05, 0.1)}),
        "REQ-COMPAT-GOLDEN-1", "TEST-GOLDEN-PARITY-1",
    ))
    cases.append(make_case(
        "train_calibrate/conformal_cp_all_errors_7", "train_calibrate",
        {"op": "clopper_pearson_upper", "errors": 5, "total": 5, "delta": 0.1},
        ok({"upper": conf["clopper_pearson_upper"](5, 5, 0.1)}),
        "REQ-COMPAT-GOLDEN-1", "TEST-GOLDEN-PARITY-1",
    ))
    cases.append(make_case(
        "train_calibrate/conformal_cp_zero_errors_8", "train_calibrate",
        {"op": "clopper_pearson_upper", "errors": 0, "total": 100, "delta": 0.1},
        # src/conformal.py:75-77,86 zero-error closed form 1 - delta ** (1 / total)
        # (scipy branch below is bypassed by both reference and Rust for errors == 0).
        ok({"upper": 1.0 - 0.1 ** (1.0 / 100.0)}),
        "REQ-COMPAT-GOLDEN-1", "TEST-GOLDEN-PARITY-1",
    ))

    # 10) error (12 cases) — REQ-COMPAT-ERRORS-2 / TEST-CONTRACT-ERRORS-1.
    # 10.1 untrained heads via DecisionEngine refuse policy; extra signature/checkpoint_dir.
    sig_plain = q["questions_signature"]({k: spec_from_dict_local(q, v) for k, v in qs_plain.items()})
    ref_untrained_exc = ref["UntrainedDecisionError"](sig_plain, "<CHECKPOINT_DIR>")
    assert ref_untrained_exc.signature == sig_plain
    cases.append(make_case(
        "error/untrained_heads_engine_0", "error",
        {"op": "untrained_heads_engine", "state": "a short question", "specs": qs_plain},
        err("UNTRAINED_HEADS", {"signature": sig_plain, "checkpoint_dir": "<CHECKPOINT_DIR>"}),
        "REQ-COMPAT-ERRORS-2", "TEST-CONTRACT-ERRORS-1",
    ))

    # 10.2 modality not supported via DecisionEngine local decide with image input.
    cases.append(make_case(
        "error/modality_not_supported_engine_1", "error",
        {"op": "modality_not_supported_engine", "state": "look at this image", "specs": qs_plain},
        err("MODALITY_NOT_SUPPORTED", {"supported": ["text"], "requested": ["image", "text"]}),
        "REQ-COMPAT-ERRORS-2", "TEST-CONTRACT-ERRORS-1",
    ))

    # 10.3 policy limit exceeded — reference PolicyError.code from AST-extracted policy.py.
    try:
        ref["policy"]["validate_policy"](SimpleNamespace(
            risk_budget=None, max_cost_units=None, max_cost_usd=5.0, latency_ms=None
        ))
        raise AssertionError("expected PolicyError")
    except Exception as exc:
        ref_limit_code = getattr(exc, "code")
    assert ref_limit_code == "POLICY_LIMIT_EXCEEDED"
    cases.append(make_case(
        "error/policy_limit_exceeded_2", "error",
        {"op": "validate_policy", "policy": {"mode": "off", "max_cost_usd": 5.0}},
        err(ref_limit_code),
        "REQ-COMPAT-ERRORS-2", "TEST-CONTRACT-POLICY-1",
    ))

    cases.append(make_case(
        "error/policy_negative_invalid_3", "error",
        {"op": "validate_policy", "policy": {"mode": "off", "risk_budget": -0.2}},
        err("REQUEST_INVALID"),
        "REQ-COMPAT-ERRORS-2", "TEST-CONTRACT-POLICY-1",
    ))

    # 10.4 policy cost unsupported (local unpriced model).
    cases.append(make_case(
        "error/policy_max_cost_usd_unsupported_4", "error",
        {"op": "validate_cost_budget", "policy": {"mode": "off", "max_cost_usd": 0.5}, "billable_model": "remote-unpriced", "priced": False},
        err("POLICY_UNSUPPORTED"),
        "REQ-COMPAT-ERRORS-2", "TEST-CONTRACT-POLICY-1",
    ))

    # 10.5 local backend feedback unsupported via DecisionEngine.feedback.
    cases.append(make_case(
        "error/feedback_unsupported_5", "error",
        {"op": "feedback_unsupported_engine", "decision": noul_d},
        err("FEEDBACK_UNSUPPORTED"),
        "REQ-COMPAT-ERRORS-2", "TEST-CONTRACT-ERRORS-1",
    ))

    # 10.6 conformal legacy method rejected (AST reference validate_certificate raises ValueError).
    legacy_cert = {
        "schema_version": "1", "method": conf["LEGACY_METHOD"], "alpha": 0.05, "delta": 0.1, "threshold": 0.2, "coverage": 0.8,
    }
    try:
        conf["validate_certificate"](legacy_cert)
        raise AssertionError("legacy certificate must be rejected by reference")
    except ValueError:
        pass
    cases.append(make_case(
        "error/conformal_legacy_method_6", "error",
        {"op": "validate_certificate", "certificate": legacy_cert},
        err(None),
        "REQ-COMPAT-ERRORS-2", "TEST-CONTRACT-ERRORS-1",
    ))

    bad_method_cert = dict(legacy_cert, method="unknown-method")
    cases.append(make_case(
        "error/conformal_method_mismatch_7", "error",
        {"op": "validate_certificate", "certificate": bad_method_cert},
        err(None),
        "REQ-COMPAT-ERRORS-2", "TEST-CONTRACT-ERRORS-1",
    ))

    # 10.8 invalid pack source (reference ValueError; Rust pack parse_source -> REQUEST_INVALID).
    try:
        ref["packs"]["parse_source"]("not-a-repo")
        raise AssertionError("invalid pack source must raise")
    except ValueError:
        pass
    cases.append(make_case(
        "error/pack_parse_source_invalid_8", "error",
        {"op": "pack_parse_source_invalid", "value": "not-a-repo"},
        err("REQUEST_INVALID"),
        "REQ-COMPAT-ERRORS-2", "TEST-GOLDEN-PACK-1",
    ))

    # 10.9 feedback check_record invalid kind (reference ValueError -> Rust REQUEST_INVALID).
    try:
        fb["check_record"]({"kind": "bogus"})
        raise AssertionError("invalid feedback kind must raise")
    except ValueError:
        pass
    cases.append(make_case(
        "error/feedback_check_record_invalid_9", "error",
        {"op": "feedback_check_record_invalid", "record": {"kind": "bogus"}},
        err("REQUEST_INVALID"),
        "REQ-COMPAT-ERRORS-2", "TEST-CONTRACT-ERRORS-1",
    ))

    # 10.10 question spec invalid type (reference ValueError -> Rust INVALID_QUESTION).
    try:
        q["spec_from_dict"]({"type": "weird", "instructions": "x"})
        raise AssertionError("unknown question type must raise")
    except ValueError:
        pass
    cases.append(make_case(
        "error/question_invalid_type_10", "error",
        {"op": "question_spec_invalid", "value": {"type": "weird", "instructions": "x"}},
        err("INVALID_QUESTION"),
        "REQ-COMPAT-ERRORS-2", "TEST-CONTRACT-ERRORS-1",
    ))

    # 10.11 SystemOne answer invalid probability (Rust protocol maps to BACKEND_UNAVAILABLE; Python ValueError).
    bad_answer = {"type": "noul", "probability": 1.5}
    try:
        proto["answer_to_result"](bad_answer)
        raise AssertionError("out-of-range noul must raise")
    except ValueError:
        pass
    cases.append(make_case(
        "error/protocol_answer_out_of_range_11", "error",
        {"op": "protocol_answer_invalid", "value": bad_answer},
        err("BACKEND_UNAVAILABLE"),
        "REQ-COMPAT-ERRORS-2", "TEST-CONTRACT-ERRORS-1",
    ))

    kinds: dict[str, int] = {}
    ids: set[str] = set()
    for c in cases:
        kinds[c["kind"]] = kinds.get(c["kind"], 0) + 1
        if c["id"] in ids:
            raise SystemExit(f"duplicate case id {c['id']}")
        ids.add(c["id"])
    expected_kinds = {
        "prompt_signature", "hash_encode", "decide", "decide_many", "protocol",
        "cascade", "feedback", "pack", "train_calibrate", "error",
    }
    if set(kinds) != expected_kinds:
        raise SystemExit(f"missing case kinds: {expected_kinds - set(kinds)}")

    return {
        "schema_version": 1,
        "reference": {"repo": str(REF_ROOT), "version": "1.16.4", "commit": "a5642ae"},
        "tolerances": {"float": 1e-5, "untrained_head": 1e-4, "gpu_bf16": 1e-3},
        "kind_counts": dict(sorted(kinds.items())),
        "cases": cases,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="verify golden/cases.json matches regeneration")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()

    doc = generate()
    text = json.dumps(doc, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if args.check:
        if not args.out.is_file():
            print(f"golden file missing: {args.out}", file=sys.stderr)
            return 1
        existing = args.out.read_text(encoding="utf-8")
        if existing != text:
            print(f"golden file is stale or hand-edited: {args.out} (run with no args or --update)", file=sys.stderr)
            return 1
        print(f"golden --check OK: {len(doc['cases'])} cases, kinds={doc['kind_counts']}")
        return 0

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text, encoding="utf-8")
    print(f"wrote {args.out}: {len(doc['cases'])} cases, kinds={doc['kind_counts']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
