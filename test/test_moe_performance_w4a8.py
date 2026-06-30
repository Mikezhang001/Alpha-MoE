"""Performance test for alpha-moe W4A8 (per-row + per-token) kernel.

Mirrors the structure of test_moe_performance.py (W8A8) but uses the W4A8 path
and the per-row + per-token paradigm. Looks up the best (block_m, bn, wn,
stages) tile per batch size from `configs/moe_jit_{E}_{N}_{K}_w4a8.json`
(produced by `jit_moe_vllm_w4a8.py`).

Usage:
    PYTHONPATH=. python test/test_moe_performance_w4a8.py
    PYTHONPATH=. python test/test_moe_performance_w4a8.py --E 512 --N 256 --K 4096
    PYTHONPATH=. python test/test_moe_performance_w4a8.py --batch-sizes 1 16 64 128
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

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

import alpha_moe  # noqa: F401 — registers torch.ops.alpha_moe.*
from alpha_moe_python.utils import pack_int4, interleave_tensor, get_best_config
from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
    moe_align_block_size,
)

DEV = "cuda:0"
FP8_E4M3_MAX = 448.0


def _bench_cuda_event(fn, warmup=3, bench=10):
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


def _build_routing(M, E, top_k, balancedness):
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


def run_one(M, E, N, K, top_k, bm, bn, wn, stages, balancedness_values,
            scaling_factor=2.5, warmup=3, bench=10):
    """Build weights once, sweep balancedness, return average us."""
    torch.manual_seed(42)
    I_per_partition = N // 2

    # Random INT4 weights in alpha-moe layout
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
        torch.rand((E, K, I_per_partition // 128), dtype=torch.float32, device=DEV)
        * 0.01 + 0.001
    )

    avg = 0.0
    for bal in balancedness_values:
        tids, weights = _build_routing(M, E, top_k, bal)
        x = torch.empty((M, K), dtype=torch.bfloat16, device=DEV).normal_(0, 0.05)
        x_fp = x.float()
        amax = x_fp.abs().amax(dim=-1).clamp(min=1e-12)
        x_scale = (amax / FP8_E4M3_MAX).to(torch.float32)
        x_q = (x_fp / x_scale.unsqueeze(-1)).to(torch.float8_e4m3fn)
        sorted_ids, exp_ids, n_post = moe_align_block_size(tids, bm, E)
        out = torch.zeros_like(x)

        def _call():
            torch.ops.alpha_moe.fused_moe_w4a8_up_down(
                x_q, x_scale, w13, w13_scale, w2, w2_scale,
                sorted_ids, exp_ids, n_post,
                weights, out, top_k,
                bm, bn, wn, stages, scaling_factor,
            )

        avg += _bench_cuda_event(_call, warmup=warmup, bench=bench)
    return avg / len(balancedness_values)


def _default_config_path(E, N, K):
    return Path(__file__).resolve().parent.parent / "configs" / (
        f"moe_jit_{E}_{N}_{K}_w4a8.json"
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--E", type=int, default=512,
                   help="num_experts (default: 512, v17)")
    p.add_argument("--N", type=int, default=512,
                   help="2 * I_per_partition (default: 512, v17 TP=4; "
                        "use --N 256 for v17 TP=8)")
    p.add_argument("--K", type=int, default=4096,
                   help="hidden_size (default: 4096, v17)")
    p.add_argument("--top-k", type=int, default=8)
    p.add_argument("--batch-sizes", type=int, nargs="+",
                   default=[1, 16, 64, 128, 256, 512, 1024])
    p.add_argument("--balancedness", type=float, nargs="+", default=[0.7, 0.5])
    p.add_argument("--warmup-iters", type=int, default=3)
    p.add_argument("--bench-iters", type=int, default=10)
    p.add_argument("--scaling-factor", type=float, default=2.5)
    p.add_argument("--config", default=None,
                   help="Path to moe_jit_{E}_{N}_{K}_w4a8.json. "
                        "Defaults to configs/moe_jit_{E}_{N}_{K}_w4a8.json.")
    args = p.parse_args()

    cfg_path = Path(args.config) if args.config else _default_config_path(
        args.E, args.N, args.K
    )
    if not cfg_path.exists():
        print(f"ERROR: config not found: {cfg_path}", file=sys.stderr)
        print(f"       Run jit_moe_vllm_w4a8.py first to tune this shape:",
              file=sys.stderr)
        print(f"       python jit_moe_vllm_w4a8.py --E {args.E} --N {args.N} "
              f"--K {args.K} --out-config {cfg_path}", file=sys.stderr)
        sys.exit(2)
    configs = json.load(open(cfg_path))

    print(f"alpha-moe W4A8 performance  E={args.E} N={args.N} K={args.K} "
          f"top_k={args.top_k}  (I_per_partition={args.N // 2})")
    print(f"config: {cfg_path}")
    print()
    print(f"{'M':>5}  {'best cfg (bm/bn/wn/st)':>22}  {'avg_us':>10}")
    print("-" * 50)

    for M in args.batch_sizes:
        cfg = configs.get(str(M))
        if cfg is None:
            print(f"{M:>5}  (no config — re-run jit_moe_vllm_w4a8.py)")
            continue
        bm, bn, wn, st = cfg["block_m"], cfg["block_n"], cfg["warp_n"], cfg["stages"]
        cfg_str = f"{bm}/{bn}/{wn}/{st}"
        try:
            us = run_one(
                M=M, E=args.E, N=args.N, K=args.K, top_k=args.top_k,
                bm=bm, bn=bn, wn=wn, stages=st,
                balancedness_values=args.balancedness,
                scaling_factor=args.scaling_factor,
                warmup=args.warmup_iters, bench=args.bench_iters,
            )
            print(f"{M:>5}  {cfg_str:>22}  {us:>10.2f}")
        except Exception as e:
            print(f"{M:>5}  {cfg_str:>22}  ERROR: {e}")


if __name__ == "__main__":
    main()
