"""PD-oriented alpha-moe W4A8 breakdown.

Diagnostic tool that maps end-to-end serving phases to the MoE layer's
effective token count M and reports per-M costs for:

  * activation FP8 per-token quantization
  * moe_align_block_size
  * output zero init
  * alpha kernel-only
  * a vLLM-apply-like full path (quant + align + zero + kernel)

Phases:

  * P / prefill: large chunked-prefill M values. E.g. 20000 prompt tokens
    with max_num_batched_tokens=16384 becomes chunks [16384, 3616].
  * D / decode: small M values, roughly the active decode concurrency,
    e.g. [1, 4, 16, 32].

Purpose: show that the alpha path itself has different cost regimes for
large-M prefill vs small-M decode, so kernel-only wins do not automatically
imply P TTFT wins in end-to-end serving.

This script is intentionally self-contained: it does not import from other
test/*.py modules so it can be run in isolation.

Usage:
    PYTHONPATH=. python test/test_moe_pd_breakdown_w4a8.py --N 512
    PYTHONPATH=. python test/test_moe_pd_breakdown_w4a8.py --N 256
    PYTHONPATH=. python test/test_moe_pd_breakdown_w4a8.py --N 512 \
        --prompt-len 20000 --max-batched-tokens 16384 --decode-ms 1,4,16,32
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

# Resolve vllm (env -> site-packages -> /root/workspace/vllm fallback).
_vllm_env = os.environ.get("ALPHA_MOE_VLLM_PATH")
if _vllm_env:
    sys.path.insert(0, _vllm_env)
try:
    import vllm  # noqa: F401
except ImportError:
    sys.path.insert(0, "/root/workspace/vllm")
    import vllm  # noqa: F401

import torch

import alpha_moe  # noqa: F401 - registers torch.ops.alpha_moe.*
from alpha_moe_python.utils import pack_int4, interleave_tensor
from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
    moe_align_block_size,
)

DEV = "cuda:0"
FP8_E4M3_MAX = 448.0


# ---------------------------------------------------------------------------
# Timing / quantization / routing helpers (self-contained; matches the
# equivalents in test_moe_performance_w4a8.py so results are comparable).
# ---------------------------------------------------------------------------

def _bench_cuda_event(fn, warmup: int = 3, bench: int = 10) -> float:
    """Time `fn` with CUDA events. Returns avg microseconds."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    s = torch.cuda.Event(enable_timing=True)
    e = torch.cuda.Event(enable_timing=True)
    times = []
    for _ in range(bench):
        s.record()
        fn()
        e.record()
        torch.cuda.synchronize()
        times.append(s.elapsed_time(e) * 1000.0)  # ms -> us
    return sum(times) / len(times)


def _quantize_x(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    x_fp = x.float()
    amax = x_fp.abs().amax(dim=-1).clamp(min=1e-12)
    x_scale = (amax / FP8_E4M3_MAX).to(torch.float32)
    x_q = (x_fp / x_scale.unsqueeze(-1)).to(torch.float8_e4m3fn)
    return x_q, x_scale


def _call_alpha_w4a8_kernel(
    x_q, x_scale, w13, w13_scale, w2, w2_scale,
    sorted_ids, exp_ids, n_post, weights, out,
    top_k: int, bm: int, bn: int, wn: int, stages: int,
    scaling_factor: float,
) -> None:
    torch.ops.alpha_moe.fused_moe_w4a8_up_down(
        x_q, x_scale, w13, w13_scale, w2, w2_scale,
        sorted_ids, exp_ids, n_post,
        weights, out, top_k,
        bm, bn, wn, stages, scaling_factor,
    )


def _build_routing(M: int, E: int, top_k: int, balancedness: float):
    uniform = torch.ones(E - 1) / (E - 1)
    skewed = torch.zeros(E - 1)
    skewed[0] = 1.0
    probs = balancedness * uniform + (1 - balancedness) * skewed
    if top_k > 1:
        tids = torch.multinomial(probs, M * (top_k - 1), replacement=True)
        tids = tids.view(M, top_k - 1).to(DEV)
        tids = torch.hstack((
            tids, torch.full((M, 1), E - 1, dtype=torch.int32, device=DEV)
        ))
    else:
        tids = torch.full((M, 1), E - 1, dtype=torch.int32, device=DEV)
    weights = torch.nn.functional.softmax(
        torch.randn((M, top_k), dtype=torch.float32, device=DEV), dim=-1
    )
    return tids, weights


# ---------------------------------------------------------------------------
# Config lookup: `configs/moe_jit_{E}_{N}_{K}_w4a8.json` with nearest-M fit.
# ---------------------------------------------------------------------------

def _default_config_path(E: int, N: int, K: int) -> Path:
    return Path(__file__).resolve().parent.parent / "configs" / (
        f"moe_jit_{E}_{N}_{K}_w4a8.json"
    )


def _get_config(configs: dict[str, Any], M: int, nearest: bool = True
                ) -> tuple[int, dict[str, Any] | None]:
    cfg = configs.get(str(M))
    if cfg is not None or not nearest:
        return M, cfg
    nearest_m = min((int(k) for k in configs), key=lambda k: abs(k - M))
    return nearest_m, configs[str(nearest_m)]


# ---------------------------------------------------------------------------
# Core breakdown: build weights once, time each apply-path component.
# ---------------------------------------------------------------------------

def _run_breakdown(
    M: int, E: int, N: int, K: int, top_k: int,
    bm: int, bn: int, wn: int, stages: int,
    balancedness_values: list[float],
    scaling_factor: float = 2.5,
    warmup: int = 3, bench: int = 10,
) -> dict[str, float]:
    """Measure alpha-moe W4A8 apply-path components for a single M.

    Times: quant, align, zero, kernel, full. Weight packing/interleaving is
    setup-only (done once per M), matching production behavior where weights
    are already in kernel format at load time.
    """
    torch.manual_seed(42)
    I_per_partition = N // 2

    w13_int8 = torch.randint(-7, 8, (E, N, K), dtype=torch.int8, device=DEV)
    w2_int8 = torch.randint(-7, 8, (E, K, I_per_partition),
                            dtype=torch.int8, device=DEV)
    w13 = interleave_tensor(pack_int4(w13_int8), rep=8)
    w2 = pack_int4(w2_int8)
    w13_scale = interleave_tensor(
        torch.rand((E, N, K // 128), dtype=torch.float32, device=DEV)
        * 0.01 + 0.001,
        rep=8,
    )
    w2_scale = (
        torch.rand((E, K, I_per_partition // 128),
                   dtype=torch.float32, device=DEV) * 0.01 + 0.001
    )

    totals = {
        "quant_us": 0.0,
        "align_us": 0.0,
        "zero_us": 0.0,
        "kernel_us": 0.0,
        "full_us": 0.0,
    }

    for bal in balancedness_values:
        tids, weights = _build_routing(M, E, top_k, bal)
        x = torch.empty((M, K), dtype=torch.bfloat16, device=DEV).normal_(0, 0.05)
        x_q, x_scale = _quantize_x(x)
        sorted_ids, exp_ids, n_post = moe_align_block_size(tids, bm, E)
        out = torch.zeros_like(x)

        def _quant_call():
            _quantize_x(x)

        def _align_call():
            moe_align_block_size(tids, bm, E)

        def _zero_call():
            torch.zeros_like(x)

        def _kernel_call():
            _call_alpha_w4a8_kernel(
                x_q, x_scale, w13, w13_scale, w2, w2_scale,
                sorted_ids, exp_ids, n_post, weights, out, top_k,
                bm, bn, wn, stages, scaling_factor,
            )

        def _full_call():
            xq, xs = _quantize_x(x)
            sids, eids, npost = moe_align_block_size(tids, bm, E)
            full_out = torch.zeros_like(x)
            _call_alpha_w4a8_kernel(
                xq, xs, w13, w13_scale, w2, w2_scale,
                sids, eids, npost, weights, full_out, top_k,
                bm, bn, wn, stages, scaling_factor,
            )

        totals["quant_us"] += _bench_cuda_event(_quant_call, warmup, bench)
        totals["align_us"] += _bench_cuda_event(_align_call, warmup, bench)
        totals["zero_us"] += _bench_cuda_event(_zero_call, warmup, bench)
        totals["kernel_us"] += _bench_cuda_event(_kernel_call, warmup, bench)
        totals["full_us"] += _bench_cuda_event(_full_call, warmup, bench)

    for key in totals:
        totals[key] /= len(balancedness_values)
    return totals


# ---------------------------------------------------------------------------
# CLI driver
# ---------------------------------------------------------------------------

def _parse_ints(csv: str) -> list[int]:
    return [int(x.strip()) for x in csv.split(",") if x.strip()]


def _prefill_chunks(prompt_len: int, max_batched_tokens: int) -> list[int]:
    chunks: list[int] = []
    remain = prompt_len
    while remain > 0:
        chunk = min(remain, max_batched_tokens)
        chunks.append(chunk)
        remain -= chunk
    return chunks


def _measure(*, M: int, cfgs: dict[str, Any],
             args: argparse.Namespace) -> dict[str, Any]:
    cfg_m, cfg = _get_config(cfgs, M, nearest=True)
    if cfg is None:
        raise RuntimeError(f"no config for M={M}")
    vals = _run_breakdown(
        M=M, E=args.E, N=args.N, K=args.K, top_k=args.top_k,
        bm=int(cfg["block_m"]), bn=int(cfg["block_n"]),
        wn=int(cfg["warp_n"]), stages=int(cfg["stages"]),
        balancedness_values=args.balancedness,
        scaling_factor=args.scaling_factor,
        warmup=args.warmup_iters, bench=args.bench_iters,
    )
    prep_us = vals["quant_us"] + vals["align_us"] + vals["zero_us"]
    full_us = vals["full_us"]
    return {
        "M": M,
        "config_M": cfg_m,
        "config": cfg,
        **vals,
        "prep_us": prep_us,
        "prep_full_ratio": prep_us / full_us if full_us else 0.0,
    }


def _print_row(label: str, row: dict[str, Any]) -> None:
    cfg = row["config"]
    cfg_s = f"{cfg['block_m']}/{cfg['block_n']}/{cfg['warp_n']}/{cfg['stages']}"
    print(
        f"{label:<10} {row['M']:>6} {row['config_M']:>6} {cfg_s:>14} "
        f"{row['quant_us']:>10.2f} {row['align_us']:>10.2f} "
        f"{row['zero_us']:>10.2f} {row['kernel_us']:>10.2f} "
        f"{row['full_us']:>10.2f} {row['prep_full_ratio']:>9.2%}"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--E", type=int, default=512)
    parser.add_argument("--N", type=int, default=512,
                        help="2 * intermediate_size_per_partition")
    parser.add_argument("--K", type=int, default=4096)
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument("--prompt-len", type=int, default=20000)
    parser.add_argument("--max-batched-tokens", type=int, default=16384)
    parser.add_argument("--decode-ms", default="1,4,16,32",
                        help="Comma separated decode M values / concurrency")
    parser.add_argument("--balancedness", type=float, nargs="+", default=[0.7, 0.5])
    parser.add_argument("--warmup-iters", type=int, default=1)
    parser.add_argument("--bench-iters", type=int, default=3)
    parser.add_argument("--scaling-factor", type=float, default=2.5)
    parser.add_argument("--config", default=None)
    parser.add_argument("--json-out", default=None)
    args = parser.parse_args()

    cfg_path = Path(args.config) if args.config else _default_config_path(
        args.E, args.N, args.K
    )
    if not cfg_path.exists():
        raise SystemExit(f"config not found: {cfg_path}")
    cfgs = json.load(open(cfg_path))

    p_chunks = _prefill_chunks(args.prompt_len, args.max_batched_tokens)
    d_ms = _parse_ints(args.decode_ms)

    print(
        f"alpha-moe W4A8 PD breakdown E={args.E} N={args.N} K={args.K} "
        f"top_k={args.top_k} prompt_len={args.prompt_len} "
        f"max_batched_tokens={args.max_batched_tokens}"
    )
    print(f"config: {cfg_path}")
    print(f"P chunks: {p_chunks}")
    print(f"D M values: {d_ms}")
    print()
    print(
        f"{'phase':<10} {'M':>6} {'cfgM':>6} {'cfg':>14} "
        f"{'quant':>10} {'align':>10} {'zero':>10} "
        f"{'kernel':>10} {'full':>10} {'prep/full':>9}"
    )
    print("-" * 104)

    rows: list[dict[str, Any]] = []
    p_rows = []
    for M in p_chunks:
        row = _measure(M=M, cfgs=cfgs, args=args)
        row["phase"] = "P"
        rows.append(row)
        p_rows.append(row)
        _print_row("P", row)

    d_rows = []
    for M in d_ms:
        row = _measure(M=M, cfgs=cfgs, args=args)
        row["phase"] = "D"
        rows.append(row)
        d_rows.append(row)
        _print_row("D", row)

    p_full = sum(r["full_us"] for r in p_rows)
    p_kernel = sum(r["kernel_us"] for r in p_rows)
    p_prep = sum(r["prep_us"] for r in p_rows)

    print()
    print("Summary per MoE layer:")
    print(
        f"  P full for {args.prompt_len} prompt tokens: {p_full:.2f} us "
        f"(kernel={p_kernel:.2f} us, prep={p_prep:.2f} us, "
        f"prep/full={p_prep / p_full:.2%})"
    )
    for row in d_rows:
        print(
            f"  D one decode step M={row['M']}: full={row['full_us']:.2f} us "
            f"(kernel={row['kernel_us']:.2f} us, "
            f"prep/full={row['prep_full_ratio']:.2%})"
        )

    if args.json_out:
        out = Path(args.json_out)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w") as f:
            json.dump({
                "config_path": str(cfg_path),
                "args": vars(args),
                "prefill_chunks": p_chunks,
                "decode_ms": d_ms,
                "summary": {
                    "p_full_us": p_full,
                    "p_kernel_us": p_kernel,
                    "p_prep_us": p_prep,
                    "p_prep_full_ratio": p_prep / p_full if p_full else 0.0,
                },
                "rows": rows,
            }, f, indent=2)
        print(f"\nsaved JSON to {out}")


if __name__ == "__main__":
    main()
