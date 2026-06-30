"""Correctness test for alpha-moe W4A8 (per-row + per-token) kernel.

Mirrors the structure of test_moe_correctness.py (W8A8) but uses the W4A8 path:
  - Weights:    int4 packed (group-128 per-row weight scale, fp32)
  - Activation: per-token fp8 (e4m3, single fp32 scale per row)
  - Intermediate (post-SwiGLU): per-token fp8 (kernel-internal)

For each (E, N, K, top_k, num_tokens) shape and a few (block_m, bn, wn, stages)
configs, we:
  1. Build random INT4 weights + bf16 group scales
  2. Run alpha-moe via torch.ops.alpha_moe.fused_moe_w4a8_up_down
  3. Run a pure-PyTorch fp32 reference (with simulated fp8 quant)
  4. Compare via cosine similarity (threshold 0.99) and max element diff

Usage:
    PYTHONPATH=. python test/test_moe_correctness_w4a8.py
    PYTHONPATH=. python test/test_moe_correctness_w4a8.py --quick   # 1 shape only
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Resolve vllm (env -> site-packages -> /root/workspace/vllm fallback).
import os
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
from alpha_moe_python.utils import pack_int4, interleave_tensor
from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
    moe_align_block_size,
)

DEV = "cuda:0"


# -----------------------------------------------------------------------------
# Pure-PyTorch fp32 reference (with simulated fp8 quantization on inputs +
# post-SwiGLU intermediate). Matches the alpha-moe W4A8 per-row + per-token
# paradigm.
# -----------------------------------------------------------------------------
FP8_E4M3_MAX = 448.0


def _quantize_fp8_per_token(x_bf16):
    x_f = x_bf16.float()
    amax = x_f.abs().amax(dim=-1).clamp(min=1e-12)
    scale = amax / FP8_E4M3_MAX
    x_fp8 = (x_f / scale.unsqueeze(-1)).to(torch.float8_e4m3fn)
    return x_fp8, scale


def _dequant_fp8_per_token(x_fp8, scale):
    return x_fp8.float() * scale.unsqueeze(-1)


def _dequant_weight_group_per_row(w_int, w_scale, group=128):
    N, K = w_int.shape
    w_f = w_int.float().reshape(N, K // group, group)
    return (w_f * w_scale.unsqueeze(-1)).reshape(N, K)


def reference_moe_w4a8(
    x_bf16, w1_int, w1_scale, w2_int, w2_scale,
    topk_ids, topk_weights, top_k, scaling_factor=1.0,
):
    """Slow but correct fp32 reference."""
    M, K = x_bf16.shape
    E, N_full, _ = w1_int.shape
    I = N_full // 2

    x_fp8, x_scale = _quantize_fp8_per_token(x_bf16)
    x_dq_all = _dequant_fp8_per_token(x_fp8, x_scale)

    out = torch.zeros(M, K, dtype=torch.float32, device=DEV)
    for t in range(M):
        x_dq = x_dq_all[t]
        for k in range(top_k):
            eid = int(topk_ids[t, k].item())
            w = float(topk_weights[t, k].item())

            w1_dq = _dequant_weight_group_per_row(w1_int[eid], w1_scale[eid])
            y = w1_dq @ x_dq  # [N]
            z = torch.nn.functional.silu(y[:I]) * y[I:]  # [I]

            # per-token fp8 of intermediate
            z_amax = z.abs().amax().clamp(min=1e-12)
            z_scale = z_amax / FP8_E4M3_MAX
            z_dq = ((z / z_scale).to(torch.float8_e4m3fn).float() * z_scale)

            w2_dq = _dequant_weight_group_per_row(w2_int[eid], w2_scale[eid])
            out[t] += w * scaling_factor * (w2_dq @ z_dq)

    return out.to(torch.bfloat16)


# -----------------------------------------------------------------------------
# Run one configuration: build inputs, run kernel + reference, compare.
# -----------------------------------------------------------------------------
def test_configuration(
    M, E, hidden, I_per_partition, top_k,
    block_m, bn, wn, stages,
    cosine_threshold=0.99, max_diff_threshold=0.5,
):
    K = hidden
    N = 2 * I_per_partition
    torch.manual_seed(42)

    # Ground-truth INT4 weights + fp32 per-row group-128 scales
    w13_int8 = torch.randint(-7, 8, (E, N, K), dtype=torch.int8, device=DEV)
    w2_int8 = torch.randint(-7, 8, (E, K, I_per_partition),
                            dtype=torch.int8, device=DEV)
    w13_scale_f32 = (
        torch.rand((E, N, K // 128), dtype=torch.float32, device=DEV)
        * 0.01 + 0.001
    )
    w2_scale_f32 = (
        torch.rand((E, K, I_per_partition // 128),
                   dtype=torch.float32, device=DEV) * 0.01 + 0.001
    )

    # Build kernel-format weights: alpha-moe expects packed int4 + SwiGLU
    # rep=8 interleave on the N axis for w13 (gate + up).
    w13_kernel = interleave_tensor(pack_int4(w13_int8), rep=8)
    w2_kernel = pack_int4(w2_int8)
    w13_scale_kernel = interleave_tensor(w13_scale_f32, rep=8)
    w2_scale_kernel = w2_scale_f32

    # Inputs
    torch.manual_seed(7)
    x = torch.randn(M, K, dtype=torch.bfloat16, device=DEV) * 0.1
    topk_ids = torch.randint(0, E, (M, top_k), dtype=torch.int32, device=DEV)
    topk_weights = torch.nn.functional.softmax(
        torch.randn(M, top_k, dtype=torch.float32, device=DEV), dim=-1
    )

    # Quant x for kernel
    x_fp = x.float()
    amax = x_fp.abs().amax(dim=-1).clamp(min=1e-12)
    x_scale = (amax / FP8_E4M3_MAX).to(torch.float32)
    x_q = (x_fp / x_scale.unsqueeze(-1)).to(torch.float8_e4m3fn)

    # moe_align + kernel
    sorted_ids, exp_ids, n_post = moe_align_block_size(topk_ids, block_m, E)
    out_kernel = torch.zeros_like(x)
    torch.ops.alpha_moe.fused_moe_w4a8_up_down(
        x_q, x_scale, w13_kernel, w13_scale_kernel, w2_kernel, w2_scale_kernel,
        sorted_ids, exp_ids, n_post,
        topk_weights, out_kernel, top_k,
        block_m, bn, wn, stages, 1.0,
    )

    # Reference (slow, fp32)
    out_ref = reference_moe_w4a8(
        x, w13_int8, w13_scale_f32, w2_int8, w2_scale_f32,
        topk_ids, topk_weights, top_k, scaling_factor=1.0,
    )

    a = out_kernel.float()
    b = out_ref.float()
    diff = (a - b).abs()
    max_d = diff.max().item()
    mean_d = diff.mean().item()
    cos = torch.nn.functional.cosine_similarity(
        a.flatten().unsqueeze(0), b.flatten().unsqueeze(0)
    ).item()
    passed = (cos > cosine_threshold) and (max_d < max_diff_threshold)
    return passed, cos, mean_d, max_d


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--quick", action="store_true",
                   help="Run only one small shape (smoke test).")
    p.add_argument("--cosine-threshold", type=float, default=0.99)
    p.add_argument("--max-diff-threshold", type=float, default=0.5)
    args = p.parse_args()

    # (label, M, E, hidden, I_per_partition, top_k)
    if args.quick:
        cases = [("smoke", 32, 4, 256, 128, 2)]
    else:
        cases = [
            ("default",     32,  4, 256,  128, 2),
            ("med",         64,  8, 512,  256, 4),
            ("big-h2048",   128, 8, 2048, 256, 4),
            ("qwen3.5-tp8", 64, 16, 2048, 128, 4),
        ]

    # Kernel-internal constraint: BN*WN/2 == 128, hidden % 256 == 0.
    # Use a small representative set of (bm, bn, wn, st) configs per shape.
    cfgs = [
        (16, 32, 8, 4),
        (8,  32, 8, 4),
        (16, 64, 4, 3),
    ]

    total = 0
    passed = 0
    failed = []
    for label, M, E, hidden, I, top_k in cases:
        for bm, bn, wn, st in cfgs:
            if M < bm and bm != 16:
                continue
            total += 1
            try:
                ok, cos, mean_d, max_d = test_configuration(
                    M, E, hidden, I, top_k, bm, bn, wn, st,
                    cosine_threshold=args.cosine_threshold,
                    max_diff_threshold=args.max_diff_threshold,
                )
                tag = "PASS" if ok else "FAIL"
                print(f"[{label:>13s}] M={M:<4d} E={E:<3d} hidden={hidden:<5d} "
                      f"I={I:<4d} top_k={top_k}  cfg={bm}/{bn}/{wn}/{st}  "
                      f"cosine={cos:.4f} max_diff={max_d:.4f} -> {tag}")
                if ok:
                    passed += 1
                else:
                    failed.append((label, bm, bn, wn, st, cos, max_d))
            except Exception as e:
                print(f"[{label:>13s}] cfg={bm}/{bn}/{wn}/{st} ERROR: {e}")
                failed.append((label, bm, bn, wn, st, None, None))

    print(f"\n{'='*80}")
    print(f"Summary: {passed}/{total} tests passed")
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
