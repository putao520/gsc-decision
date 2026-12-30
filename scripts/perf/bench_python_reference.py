#!/usr/bin/env python3
"""Python reference benchmark for gsc-decision task 5.3 (REQ-PERF-BENCH-5).

Measures the Python reference `decision-cascade` on the same fixtures as the
Rust criterion benches:
  1. DecisionService(dim=64, seed=0) hash encoder, 3-question decide latency and
     8-thread concurrent throughput (mirrors `benches/engine.rs` decide_hash_3q /
     decide_concurrent_8).
  2. A 2-layer GPT-2 PyTorch CPU model mathematically equivalent to
     `kernels/graph.rs::forward_gpt2` with `benches/kernels.rs::SyntheticWeights::gpt2`
     and `benches/kernels.rs::forward_gpt2` tokens (batch 8, seq 64).

Pure stdlib + the environment's torch. Run with the reference venv's python
(`PYTHONDONTWRITEBYTECODE=1` / `-B` recommended). Prints JSON to stdout and
optionally writes `--output`. Exits non-zero with a clear stderr message on error.
"""

from __future__ import annotations

import sys

# Must be set before importing reference modules so no .pyc files are written
# into the read-only reference checkout.
sys.dont_write_bytecode = True

import argparse
import concurrent.futures
import json
import logging
import math
import os
import platform
import subprocess
import threading
import time
import traceback
from pathlib import Path

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ.setdefault("DECISION_BACKEND", "local")
os.environ.setdefault("DECISION_OTEL", "0")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

PERCENTILE_METHOD = "linear_interpolation"

# Fixtures from crates/gsc-decision-core/benches/engine.rs (three_questions and
# bench_engine state string, lines 19-49 and 141-144).
STATE = "Customer reports duplicate billing charge on invoice #4821 and requests a refund."

# GPT-2 config from crates/gsc-decision-core/benches/kernels.rs (lines 357-380).
GPT2_HIDDEN = 768
GPT2_LAYERS = 2
GPT2_HEADS = 12
GPT2_INTER = 3072
GPT2_VOCAB = 2048
GPT2_MAX_POS = 256
GPT2_EPS = 1e-5
GPT2_SEQ = 64
GPT2_BATCH = 8


def percentile(values: list[float], q: float) -> float:
    """Linear-interpolated quantile on sorted copy: rank = (n - 1) * q/100."""
    if not values:
        raise ValueError("percentile of empty sample list")
    s = sorted(values)
    if len(s) == 1:
        return float(s[0])
    pos = (len(s) - 1) * (q / 100.0)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return float(s[lo])
    frac = pos - lo
    return float(s[lo] + (s[hi] - s[lo]) * frac)


def det_vec(length: int, scale: float, torch):
    """Exact mirror of benches/kernels.rs::det_vec in f32 arithmetic.

    Rust: (((i * 37 + 11) % 97) as f32 - 48.0) * scale  (scale is f32).
    """
    idx = torch.arange(length, dtype=torch.int64)
    ints = ((idx * 37 + 11) % 97).to(torch.float32) - 48.0
    scale_f32 = torch.tensor(scale, dtype=torch.float32)
    return ints * scale_f32


class SyntheticGpt2:
    """Factory wrapper; actual nn.Module is built once torch is imported."""

    @staticmethod
    def build(torch, nn, F):
        class _Model(nn.Module):
            """2-layer causal GPT-2 mirroring forward_gpt2 (graph.rs:513-697).

            WeightSource stores linear weights as [out, in] row-major
            (graph.rs:225, graph.rs:399-414, cpu.rs:126-160 `linear` computes
            x @ W^T + b by transposing W to [in, out] for GEMM). Therefore
            `torch.nn.functional.linear(x, W, b)` with W shaped [out, in]
            matches Rust without any transpose of the generated vector.
            Activation is `Activation::Gelu` (exact erf GELU), because
            ModelConfig.activation is explicitly `"gelu"` in kernels.rs:365
            and graph.rs:240 maps `"gelu"` -> `Activation::Gelu`
            (`cpu.rs:554-557` erf GELU, not gelu_tanh).
            """

            def __init__(self) -> None:
                super().__init__()
                h = GPT2_HIDDEN
                self.num_heads = GPT2_HEADS
                self.head_dim = h // GPT2_HEADS
                self.register_buffer(
                    "wte", det_vec(GPT2_VOCAB * h, 0.01, torch).view(GPT2_VOCAB, h)
                )
                self.register_buffer(
                    "wpe", det_vec(GPT2_MAX_POS * h, 0.01, torch).view(GPT2_MAX_POS, h)
                )
                self.register_buffer("ln_f_w", torch.ones(h))
                self.register_buffer("ln_f_b", torch.zeros(h))
                mask = torch.ones(GPT2_SEQ, GPT2_SEQ, dtype=torch.bool).triu(1)
                self.register_buffer(
                    "causal_mask", mask.view(1, 1, GPT2_SEQ, GPT2_SEQ)
                )

                self.layers_params: list[dict[str, torch.Tensor]] = []
                for layer in range(GPT2_LAYERS):
                    p = {
                        # SyntheticWeights::gpt2 keys are transformer.h.{i}.* and
                        # transformer.{wte,wpe,ln_f}.* (kernels.rs:27-62); both
                        # resolve identically via prefixes ["transformer.", ""].
                        "ln1_w": torch.ones(h),
                        "ln1_b": torch.zeros(h),
                        # linear_w(..., hidden, hidden*3, c_attn_w, ...) ->
                        # out_dim=2304, in_dim=768 (graph.rs:585-592, 409).
                        "c_attn_w": det_vec(h * 3 * h, 0.002, torch).view(3 * h, h),
                        "c_attn_b": torch.zeros(3 * h),
                        # linear_w(..., hidden, hidden, c_proj_w, ...) ->
                        # out_dim=768, in_dim=768 (graph.rs:617-625).
                        "c_proj_w": det_vec(h * h, 0.002, torch).view(h, h),
                        "c_proj_b": torch.zeros(h),
                        "ln2_w": torch.ones(h),
                        "ln2_b": torch.zeros(h),
                        # linear_w(..., hidden, inter, fc_w, ...) ->
                        # out_dim=3072, in_dim=768 (graph.rs:658-666).
                        "c_fc_w": det_vec(GPT2_INTER * h, 0.002, torch).view(GPT2_INTER, h),
                        "c_fc_b": torch.zeros(GPT2_INTER),
                        # linear_w(..., inter, hidden, out_w, ...) ->
                        # out_dim=768, in_dim=3072 (graph.rs:678-687).
                        "mlp_out_w": det_vec(h * GPT2_INTER, 0.002, torch).view(h, GPT2_INTER),
                        "mlp_out_b": torch.zeros(h),
                    }
                    for key, tensor in p.items():
                        name = f"l{layer}_{key}"
                        self.register_buffer(name, tensor)
                        p[key] = getattr(self, name)
                    self.layers_params.append(p)

            def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
                # graph.rs:533-549: token embedding (scale 1.0) + absolute wpe[0..seq]
                bsz, seq = input_ids.shape
                h = self.wte[input_ids] + self.wpe[:seq].unsqueeze(0)
                attn_scale = 1.0 / math.sqrt(self.head_dim)  # graph.rs:551
                for p in self.layers_params:
                    # graph.rs:556-572 pre-norm ln_1
                    normed = F.layer_norm(
                        h, (GPT2_HIDDEN,), p["ln1_w"], p["ln1_b"], GPT2_EPS
                    )
                    # graph.rs:585-592 linear c_attn -> [B, seq, 3*hidden]
                    qkv = F.linear(normed, p["c_attn_w"], p["c_attn_b"])
                    # graph.rs:596-603 contiguous split q | k | v along hidden axis
                    q, k, v = qkv.split(GPT2_HIDDEN, dim=-1)
                    # cpu.rs:401-433 layout: [seq, heads*head_dim] -> heads on axis 1
                    q = q.view(bsz, seq, self.num_heads, self.head_dim).transpose(1, 2)
                    k = k.view(bsz, seq, self.num_heads, self.head_dim).transpose(1, 2)
                    v = v.view(bsz, seq, self.num_heads, self.head_dim).transpose(1, 2)
                    # cpu.rs:405-433 causal attention over keys 0..=i, scale=1/sqrt(head_dim)
                    scores = torch.matmul(q, k.transpose(-2, -1)) * attn_scale
                    scores = scores.masked_fill(self.causal_mask[:, :, :seq, :seq], float("-inf"))
                    probs = torch.softmax(scores, dim=-1)
                    ctx = torch.matmul(probs, v)  # [B, heads, seq, head_dim]
                    ctx = ctx.transpose(1, 2).contiguous().view(bsz, seq, GPT2_HIDDEN)
                    # graph.rs:617-628 linear c_proj + residual_add
                    h = h + F.linear(ctx, p["c_proj_w"], p["c_proj_b"])

                    # graph.rs:632-646 pre-norm ln_2
                    normed2 = F.layer_norm(
                        h, (GPT2_HIDDEN,), p["ln2_w"], p["ln2_b"], GPT2_EPS
                    )
                    # graph.rs:658-667 linear c_fc + exact erf GELU (activation="gelu")
                    mlp = F.linear(normed2, p["c_fc_w"], p["c_fc_b"])
                    mlp = F.gelu(mlp, approximate="none")
                    # graph.rs:678-689 linear mlp.c_proj + residual_add
                    h = h + F.linear(mlp, p["mlp_out_w"], p["mlp_out_b"])

                # graph.rs:692-697 final layer_norm ln_f (last_hidden_state, no lm_head)
                return F.layer_norm(h, (GPT2_HIDDEN,), self.ln_f_w, self.ln_f_b, GPT2_EPS)

        return _Model().eval()


def resolve_reference_version(ref_path: Path, ref_version: str) -> str:
    proc = subprocess.run(
        ["git", "-C", str(ref_path), "rev-parse", "--short=7", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    commit = proc.stdout.strip() if proc.returncode == 0 and proc.stdout.strip() else "unknown"
    return f"v{ref_version} (commit {commit})"


def build_questions(NoulSpec, ChoiceSpec, ScoreSpec):
    # Mirrors three_questions() in benches/engine.rs:19-49.
    return {
        "urgent": NoulSpec(
            instructions="Is this urgent?",
            criteria=("Needs immediate action", "Can wait"),
        ),
        "team": ChoiceSpec(
            instructions="Which team should handle it?",
            options=("billing", "technical", "sales"),
            criteria=None,
        ),
        "severity": ScoreSpec(
            instructions="How severe is it?",
            levels=("low", "medium", "high"),
            criteria=None,
        ),
    }


def bench_hash_decide(service_cls, questions_mod, samples: int, concurrent_requests: int) -> tuple[dict, dict]:
    NoulSpec, ChoiceSpec, ScoreSpec, build_prompt = (
        questions_mod.NoulSpec,
        questions_mod.ChoiceSpec,
        questions_mod.ScoreSpec,
        questions_mod.build_prompt,
    )
    questions = build_questions(NoulSpec, ChoiceSpec, ScoreSpec)
    # DecisionService defaults: cache_size=256, untrained_policy="allow",
    # choice_head="linear", question_router="off", checkpoint_dir=None.
    service = service_cls(dim=64, seed=0)

    for _ in range(50):
        out = service.decide(STATE, questions)
    if len(out) != 3:
        raise RuntimeError(f"expected 3 decisions from warmup, got {len(out)}")

    durations_ns: list[int] = []
    for _ in range(samples):
        t0 = time.perf_counter_ns()
        service.decide(STATE, questions)
        t1 = time.perf_counter_ns()
        durations_ns.append(t1 - t0)

    lat_ms = [d / 1e6 for d in durations_ns]
    sum_seconds = sum(durations_ns) / 1e9
    p50_ms = percentile(lat_ms, 50)
    p95_ms = percentile(lat_ms, 95)
    mean_ms = sum(lat_ms) / len(lat_ms)

    # Uncached encoder-only latency: service.encoder.encode(prompts) bypasses
    # _encode_prompts' feature cache (prompt strings built by reference build_prompt).
    prompts = [build_prompt(STATE, spec) for spec in questions.values()]
    for _ in range(10):
        service.encoder.encode(prompts)
    enc_ms: list[float] = []
    for _ in range(samples):
        t0 = time.perf_counter_ns()
        service.encoder.encode(prompts)
        t1 = time.perf_counter_ns()
        enc_ms.append((t1 - t0) / 1e6)

    hash_section = {
        "python_p50_ms": p50_ms,
        "python_p95_ms": p95_ms,
        "python_mean_ms": mean_ms,
        "python_throughput_per_sec": samples / sum_seconds,
        "samples": samples,
        "percentile_method": PERCENTILE_METHOD,
        "feature_cache_size": service.cache_size,
        "warmup_calls": 50,
        "encode_p50_ms": percentile(enc_ms, 50),
        "encode_p95_ms": percentile(enc_ms, 95),
    }

    # Concurrent 8 closed-loop-style chunks over shared warmed service, all 8
    # workers released by a Barrier(9) together with the main thread.
    workers = 8
    base, rem = divmod(concurrent_requests, workers)
    chunk_sizes = [base + (1 if i < rem else 0) for i in range(workers)]
    actual_requests = sum(chunk_sizes)
    barrier = threading.Barrier(workers + 1)

    def worker(n: int) -> None:
        barrier.wait()
        for _ in range(n):
            service.decide(STATE, questions)

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(worker, n) for n in chunk_sizes]
        t_start = time.perf_counter()
        barrier.wait()
        concurrent.futures.wait(futures)
        t_end = time.perf_counter()
        for f in futures:
            f.result()  # fail-closed: propagate any worker exception

    wall_seconds = t_end - t_start
    concurrent_section = {
        "wall_seconds": wall_seconds,
        "requests": actual_requests,
        "throughput_per_sec": actual_requests / wall_seconds,
        "workers": workers,
    }
    return hash_section, concurrent_section


def bench_gpt2(torch, nn, F, args) -> dict:
    torch.set_num_threads(args.torch_threads)
    model = SyntheticGpt2.build(torch, nn, F)
    tokens = [(t * 13) % GPT2_VOCAB for t in range(GPT2_SEQ)]
    input_ids = torch.tensor([tokens] * GPT2_BATCH, dtype=torch.long)
    if input_ids.shape != (GPT2_BATCH, GPT2_SEQ):
        raise RuntimeError(f"unexpected input_ids shape {tuple(input_ids.shape)}")

    # Layout / math smoke check (once, outside timed loop): verify linear weights
    # have [out, in] shapes consumed by F.linear and batched forward equals single
    # sequence forward (Rust `forward` takes a single tokens slice of len seq).
    for layer in range(GPT2_LAYERS):
        p = model.layers_params[layer]
        assert p["c_attn_w"].shape == (3 * GPT2_HIDDEN, GPT2_HIDDEN), p["c_attn_w"].shape
        assert p["c_proj_w"].shape == (GPT2_HIDDEN, GPT2_HIDDEN), p["c_proj_w"].shape
        assert p["c_fc_w"].shape == (GPT2_INTER, GPT2_HIDDEN), p["c_fc_w"].shape
        assert p["mlp_out_w"].shape == (GPT2_HIDDEN, GPT2_INTER), p["mlp_out_w"].shape
        assert p["c_attn_w"].shape[0] != p["c_attn_w"].shape[1]  # guards accidental transpose

    with torch.no_grad():
        for _ in range(3):
            out = model(input_ids)
        single = model(input_ids[:1])

    if tuple(out.shape) != (GPT2_BATCH, GPT2_SEQ, GPT2_HIDDEN):
        raise RuntimeError(f"unexpected last_hidden_state shape {tuple(out.shape)}")
    if not bool(torch.isfinite(out).all()):
        raise RuntimeError("non-finite values in GPT-2 output")
    max_diff = float((out[0] - single[0]).abs().max().item())
    torch.testing.assert_close(out[0], single[0], atol=1e-4, rtol=1e-4)
    for b in range(1, GPT2_BATCH):
        torch.testing.assert_close(out[b], out[0], atol=1e-4, rtol=1e-4)

    batch_ms: list[float] = []
    with torch.no_grad():
        for _ in range(args.gpt2_samples):
            t0 = time.perf_counter_ns()
            model(input_ids)
            t1 = time.perf_counter_ns()
            batch_ms.append((t1 - t0) / 1e6)

    batch_p50 = percentile(batch_ms, 50)
    batch_p95 = percentile(batch_ms, 95)
    return {
        "batch": GPT2_BATCH,
        "seq_len": GPT2_SEQ,
        "hidden_size": GPT2_HIDDEN,
        "num_layers": GPT2_LAYERS,
        "num_heads": GPT2_HEADS,
        "torch_threads": torch.get_num_threads(),
        "python_batch8_p50_ms": batch_p50,
        "python_batch8_p95_ms": batch_p95,
        "python_per_seq_p50_ms": batch_p50 / GPT2_BATCH,
        "python_per_seq_p95_ms": batch_p95 / GPT2_BATCH,
        "samples_batch": len(batch_ms),
        "percentile_method": PERCENTILE_METHOD,
        "gelu": "erf (approximate='none', ModelConfig.activation='gelu')",
        "linear_weight_layout": "[out, in] (graph.rs:225, linear_w out_dim x in_dim)",
        "smoke_max_abs_diff_batch_vs_single": max_diff,
    }


def parse_args(argv: list[str] | None = None):
    default_ref = os.environ.get("DECISION_REF_REPO", "~/code/tools/decision-cascade")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ref-repo", default=default_ref, help="Path to Python reference checkout")
    parser.add_argument("--output", default=None, help="Optional JSON output file path")
    parser.add_argument("--samples", type=int, default=1000, help="Single-call decide and encode samples")
    parser.add_argument("--concurrent-requests", type=int, default=8000, help="Total requests across 8 workers")
    parser.add_argument("--gpt2-samples", type=int, default=15, help="Batch-8 GPT-2 timed forwards")
    parser.add_argument("--torch-threads", type=int, default=1, help="torch.set_num_threads for GPT-2 bench")
    args = parser.parse_args(argv)
    for name in ("samples", "concurrent_requests", "gpt2_samples", "torch_threads"):
        if getattr(args, name) < 1:
            parser.error(f"--{name.replace('_', '-')} must be >= 1, got {getattr(args, name)}")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    ref_path = Path(args.ref_repo).expanduser().resolve()
    service_file = ref_path / "api" / "server" / "service.py"
    questions_file = ref_path / "src" / "sampler" / "questions.py"
    if not service_file.is_file() or not questions_file.is_file():
        raise FileNotFoundError(
            f"reference repository incomplete at {ref_path}: missing {service_file} or {questions_file}"
        )

    logging.getLogger().setLevel(logging.WARNING)
    logging.getLogger("decision.service").setLevel(logging.WARNING)

    sys.path.insert(0, str(ref_path))
    try:
        import torch
        import torch.nn as nn
        import torch.nn.functional as F
    except ImportError as exc:
        raise RuntimeError(
            f"torch is required in the executing python environment ({sys.executable}): {exc}"
        ) from exc

    try:
        from api.server.service import DecisionService
        from src import __version__ as ref_version
        from src.sampler import questions as questions_mod
    except ImportError as exc:
        raise RuntimeError(
            f"failed to import Python reference from {ref_path} with {sys.executable}: {exc}. "
            "The environment must provide reference import dependencies (e.g. torch, Pillow, opentelemetry-api)."
        ) from exc

    hash_section, concurrent_section = bench_hash_decide(
        DecisionService, questions_mod, args.samples, args.concurrent_requests
    )
    gpt2_section = bench_gpt2(torch, nn, F, args)

    result = {
        "schema_version": 1,
        "reference": {
            "path": str(ref_path),
            "version": resolve_reference_version(ref_path, ref_version),
        },
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "cpu_count": os.cpu_count(),
        "percentile_method": PERCENTILE_METHOD,
        "hash_decide_3q": hash_section,
        "hash_decide_3q_concurrent_8": concurrent_section,
        "gpt2_cpu_synthetic_2layer": gpt2_section,
    }

    text = json.dumps(result, indent=2, ensure_ascii=False)
    if args.output:
        out_path = Path(args.output).expanduser()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text + "\n", encoding="utf-8")
    print(text, flush=True)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except Exception as exc:
        print(f"bench_python_reference.py failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        traceback.print_exc(file=sys.stderr)
        sys.exit(1)
