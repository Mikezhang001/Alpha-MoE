"""Benchmark alpha-moe fused MoE kernels vs vLLM CUTLASS grouped MoE (W4A8, W8A8).

Mirrors the layout of vLLM's `benchmarks/kernels/benchmark_machete.py` but for
MoE MLP (up + swiglu + down) instead of a single GEMM. Compares up to 4 impls
per problem shape:

  * alpha w4a8     : torch.ops.alpha_moe.fused_moe_w4a8_up_down  (fused)
  * alpha w8a8     : torch.ops.alpha_moe.fused_moe_w8a8_up_down  (fused)
  * cutlass w4a8   : torch.ops._C.cutlass_w4a8_moe_mm x2 + silu_and_mul + fp8 quant
  * cutlass fp8    : torch.ops._C.cutlass_moe_mm     x2 + silu_and_mul + fp8 quant

Alpha reads x directly and permutes internally via moe_align_block_size.
CUTLASS consumes an explicit per-expert-contiguous permuted activation buffer.
Per-expert token counts are derived from a shared random topk_ids so both
impls see the same load distribution.

Weight layouts follow the existing correctness tests:
  - alpha w4a8  (test_moe_correctness_w4a8.py):
      w13 = interleave_tensor(pack_int4(int8[-7,7]), rep=8)  # uint8 [E, N, K/2]
      w2  = pack_int4(int8[-7,7])                            # uint8 [E, K, I/2]
      per-row K-group-128 fp32 scales, interleaved on N for w13
  - alpha w8a8  (test_moe_correctness.py / test_moe_performance.py):
      w13 = torch.randn(...).to(fp8_e4m3fn)                  # fp8   [E, N, K]
      w2  = torch.randn(...).to(fp8_e4m3fn)                  # fp8   [E, K, I]
      per-(128x128)-block fp32 scales
  - cutlass w4a8 (tests/kernels/quantization/test_cutlass_w4a8_moe.py):
      w13_packed = pack_rows(same int8 & 0x0F).t().contiguous()  # int32 [E, N, K/8]
      then cutlass_encode_and_reorder_int4b_grouped -> internal layout
      per-K-group-128 fp8 scales + per-out-ch fp32 chan scales
  - cutlass fp8 grouped:
      w13 = randn.to(fp8), per-out-ch fp32 scale + per-act-token quant

Usage:

    # Single shape (may crash on some (impl, M) combos; see --isolate below)
    python test/benchmark_moe_alpha_vs_cutlass.py --Ms 1 4 32 128 1024 4096 \
        --top-k 8 shape --E 512 --N 512 --K 4096

    # Predefined model shapes
    python test/benchmark_moe_alpha_vs_cutlass.py --Ms 1 32 1024 4096 \
        --top-k 8 model_bench --model qwen35-397b --tp 4

    # RECOMMENDED for full sweeps: run each (impl, M) in a subprocess so one
    # bad kernel doesn't kill everything downstream.
    python test/benchmark_moe_alpha_vs_cutlass.py --Ms 1 4 32 128 1024 4096 \
        --top-k 8 --isolate model_bench --model qwen35-397b --tp 4

    # Skip individual impls (may repeat)
    python test/benchmark_moe_alpha_vs_cutlass.py --skip alpha_w8a8 shape ...

Known caveats (why --isolate exists):
  * alpha_w8a8 / alpha_w4a8 have some tuned tiles that write past their SMEM
    allocation on specific (M, tile) combos (e.g. v17 TP=8 M=4 stages=5,
    v17 TP=4 M=4096 stages=4). They complete but poison the CUDA context so
    the next kernel in the same process fails with "illegal instruction" /
    "illegal memory access". --isolate spawns one subprocess per (impl, M).
  * The raw vLLM cutlass_moe_mm op (fp8 grouped) also crashes on some
    (Mt, N, K) combos where Ms_per_expert has zeros - the default kernel's
    can_implement doesn't cover them cleanly. --isolate + --min-per-expert 1
    (default) mitigates but doesn't fully avoid this.
  * cutlass w4a8 grouped requires intermediate_size % 256 == 0 (vLLM's
    CompressedTensorsW4A8Fp8MoEMethod.create_weights assertion). It is
    auto-disabled for shapes that violate this (e.g. Qwen3.5 TP=8, I=128).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

# ---------------------------------------------------------------------------
# vLLM resolution (env -> site-packages -> /root/workspace/vllm fallback)
# ---------------------------------------------------------------------------
_vllm_env = os.environ.get("ALPHA_MOE_VLLM_PATH")
if _vllm_env:
    sys.path.insert(0, _vllm_env)
try:
    import vllm  # noqa: F401
except ImportError:
    sys.path.insert(0, "/root/workspace/vllm")
    import vllm  # noqa: F401

import torch
import torch.utils.benchmark as TBenchmark

import alpha_moe  # noqa: F401 - registers torch.ops.alpha_moe.*
from alpha_moe_python.utils import (
    get_best_config,
    interleave_tensor,
    pack_int4,
)
from vllm import _custom_ops as ops
from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
    moe_align_block_size,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import pack_rows

DEV = "cuda:0"
FP8_E4M3_MAX = 448.0
GROUP_SIZE = 128

# ---------------------------------------------------------------------------
# Predefined model shapes: name -> {tp: (E, N=2*I_partition, K, top_k)}
# ---------------------------------------------------------------------------
MODEL_SHAPES: dict[str, dict[int, tuple[int, int, int, int]]] = {
    "qwen35-397b": {                    # v17 (E=512, hidden=4096, I=256, top_k=8)
        4: (512, 512, 4096, 8),         # TP=4: I_part=256, N=512
        8: (512, 256, 4096, 8),         # TP=8: I_part=128, N=256
    },
    "deepseek-v3-like": {               # (E=257, hidden=7168, I=128, top_k=8)
        1: (257, 256, 7168, 8),
    },
}

# ---------------------------------------------------------------------------
# Bench helpers
# ---------------------------------------------------------------------------

def bench_fn(label: str, sub_label: str, description: str,
             fn: Callable, min_run_time: float = 1.0):
    for _ in range(3):      # warm up
        fn()
    torch.cuda.synchronize()
    res = TBenchmark.Timer(
        stmt="fn()",
        globals={"fn": fn},
        label=label,
        sub_label=sub_label,
        description=description,
    ).blocked_autorange(min_run_time=min_run_time)
    # Force sync + drop cached buffers so a buggy kernel's stray writes to a
    # freed block don't corrupt the *next* impl's fresh allocation.
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    return res


def print_timers(timers):
    TBenchmark.Compare(timers).print()


# ---------------------------------------------------------------------------
# Shared tensor container
# ---------------------------------------------------------------------------

@dataclass
class MoETensors:
    # Problem sizing
    M: int
    E: int
    N: int
    K: int
    top_k: int
    group_size: int = GROUP_SIZE

    # Per-forward routing (rebuilt for each M)
    topk_ids: torch.Tensor = field(default_factory=lambda: torch.empty(0))
    topk_weights: torch.Tensor = field(default_factory=lambda: torch.empty(0))
    Ms_per_expert: list[int] = field(default_factory=list)
    x: torch.Tensor = field(default_factory=lambda: torch.empty(0))

    # --- alpha w4a8 weights ---
    a_w13_int4_pack: torch.Tensor | None = None    # uint8 [E, N, K/2] interleaved
    a_w13_scale_f32: torch.Tensor | None = None    # fp32 [E, N, K/128] interleaved
    a_w2_int4_pack: torch.Tensor | None = None     # uint8 [E, K, I/2]
    a_w2_scale_f32: torch.Tensor | None = None     # fp32 [E, K, I/128]

    # --- alpha w8a8 weights ---
    a_w13_fp8: torch.Tensor | None = None          # fp8 [E, N, K]
    a_w13_block_scale: torch.Tensor | None = None  # fp32 [E, N/128, K/128]
    a_w2_fp8: torch.Tensor | None = None           # fp8 [E, K, I]
    a_w2_block_scale: torch.Tensor | None = None   # fp32 [E, K/128, I/128]

    # --- cutlass w4a8 weights (encode_and_reorder output) ---
    c_w13_packed: torch.Tensor | None = None
    c_w2_packed: torch.Tensor | None = None
    c_w13_group_scale: torch.Tensor | None = None
    c_w2_group_scale: torch.Tensor | None = None
    c_w13_chan_scale: torch.Tensor | None = None   # fp32 [E, N, 1]
    c_w2_chan_scale: torch.Tensor | None = None    # fp32 [E, K, 1]
    c_b_strides_13: torch.Tensor | None = None
    c_b_strides_2: torch.Tensor | None = None

    # --- cutlass fp8 grouped weights ---
    cfp8_w13: torch.Tensor | None = None           # fp8 [E, K, N]
    cfp8_w2: torch.Tensor | None = None            # fp8 [E, I, K]
    cfp8_w13_scale: torch.Tensor | None = None     # fp32 [E, N]
    cfp8_w2_scale: torch.Tensor | None = None      # fp32 [E, K]


# ---------------------------------------------------------------------------
# Routing helpers
# ---------------------------------------------------------------------------

def build_routing(M: int, E: int, top_k: int, balancedness: float = 0.7,
                  seed: int = 42, min_per_expert: int = 0,
                  ) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
    """Returns (topk_ids [M, top_k] int32, topk_weights [M, top_k] fp32,
    Ms_per_expert list[len=E]).

    ``min_per_expert`` guarantees every expert gets at least that many tokens
    in the derived Ms_per_expert accounting used by the CUTLASS grouped path.
    Some CUTLASS group-GEMM schedules don't tolerate m=0 experts (return a
    non-Success status from gemm_op.run), so bumping the count away from 0
    keeps the microbenchmark deterministic. topk_ids/topk_weights themselves
    are NOT rebalanced -- they only feed alpha's moe_align_block_size, which
    handles empty experts correctly.
    """
    g = torch.Generator(device="cpu").manual_seed(seed)
    uniform = torch.full((E,), 1.0 / E)
    skewed = torch.zeros(E); skewed[0] = 1.0
    probs = balancedness * uniform + (1 - balancedness) * skewed
    ids = torch.multinomial(probs, M * top_k, replacement=True,
                            generator=g).view(M, top_k).to(torch.int32)
    topk_ids = ids.to(DEV)
    topk_weights = torch.nn.functional.softmax(
        torch.randn(M, top_k, generator=g).to(DEV), dim=-1,
    )
    Ms_per_expert = torch.bincount(ids.view(-1), minlength=E).tolist()
    if min_per_expert > 0:
        # Redistribute: for every expert with m < min, steal from the heaviest.
        deficits = [max(0, min_per_expert - m) for m in Ms_per_expert]
        total_deficit = sum(deficits)
        if total_deficit > 0:
            hot = max(range(E), key=lambda i: Ms_per_expert[i])
            if Ms_per_expert[hot] > total_deficit:
                Ms_per_expert[hot] -= total_deficit
                for i, d in enumerate(deficits):
                    Ms_per_expert[i] += d
    return topk_ids, topk_weights, Ms_per_expert


# ---------------------------------------------------------------------------
# Weight setup: alpha w4a8 / w8a8 -- follows test_moe_correctness_w4a8.py and
# test_moe_correctness.py exactly.
# ---------------------------------------------------------------------------

def setup_alpha_w4a8(t: MoETensors, w13_int8: torch.Tensor, w2_int8: torch.Tensor,
                     w13_scale_f32: torch.Tensor, w2_scale_f32: torch.Tensor) -> None:
    """Build alpha-moe W4A8 kernel-format weights from shared int8 int4 data."""
    t.a_w13_int4_pack = interleave_tensor(pack_int4(w13_int8), rep=8)
    t.a_w2_int4_pack = pack_int4(w2_int8)
    t.a_w13_scale_f32 = interleave_tensor(w13_scale_f32, rep=8)
    t.a_w2_scale_f32 = w2_scale_f32


def setup_alpha_w8a8(t: MoETensors) -> None:
    """Build alpha-moe W8A8 kernel-format weights (independent of int4 data)."""
    E, N, K = t.E, t.N, t.K
    I = N // 2
    torch.manual_seed(2345)
    t.a_w13_fp8 = torch.randn((E, N, K), device=DEV).to(torch.float8_e4m3fn)
    t.a_w2_fp8 = torch.randn((E, K, I), device=DEV).to(torch.float8_e4m3fn)
    t.a_w13_block_scale = (
        torch.rand((E, N // GROUP_SIZE, K // GROUP_SIZE),
                   dtype=torch.float32, device=DEV) * 0.01
    )
    t.a_w2_block_scale = (
        torch.rand((E, K // GROUP_SIZE, I // GROUP_SIZE),
                   dtype=torch.float32, device=DEV) * 0.01
    )


# ---------------------------------------------------------------------------
# Weight setup: cutlass w4a8 grouped -- mirrors vLLM
# tests/kernels/quantization/test_cutlass_w4a8_moe.py:cutlass_quantize + preprocess.
# ---------------------------------------------------------------------------

def _cutlass_pack_int4_weight(w_int8: torch.Tensor) -> torch.Tensor:
    """Pack int8 int4 tensor [K, N] -> int32 packed [N, K/8] per vLLM convention.

    vLLM's pack_rows expects (size_k, size_n), packs 8 int4 along K into one
    int32 (little-endian nibbles), then the MoE layer transposes to (N, K/8).
    Uses `w & 0x0F` so signed int4 (-8..7) map to unsigned int4b8 (0..15),
    matching what cutlass_encode_and_reorder_int4b_grouped expects (it later
    treats the input as signed int4 via convert_packed_uint4b8_to_signed_int4).
    """
    K, N = w_int8.shape
    assert K % 8 == 0, f"cutlass w4a8 requires K % 8 == 0 (got K={K})"
    packed = pack_rows(w_int8 & 0x0F, 4, K, N)         # int32 [K/8, N]
    return packed.t().contiguous()                     # int32 [N, K/8]


def setup_cutlass_w4a8(t: MoETensors, w13_int8: torch.Tensor,
                       w2_int8: torch.Tensor,
                       w13_scale_f32: torch.Tensor,
                       w2_scale_f32: torch.Tensor) -> None:
    """Build cutlass_w4a8_moe_mm-format weights from shared int8 int4 data.

    Shared inputs:
      w13_int8      : int8 [E, N, K]   values in [-7, 7]
      w2_int8       : int8 [E, K, I]   values in [-7, 7]
      w13_scale_f32 : fp32 [E, N, K/128] group scale
      w2_scale_f32  : fp32 [E, K, I/128] group scale

    Cutlass MoE expects (see CompressedTensorsW4A8Fp8MoEMethod):
      w13_weight_packed  : int32 [E, N, K/8]   (later encode+reorder to internal layout)
      w2_weight_packed   : int32 [E, K, I/8]
      w13_weight_scale   : fp8  [E, K/128, N]  packed via cutlass_pack_scale_fp8
      w2_weight_scale    : fp8  [E, I/128, K]
      w13_weight_chan_scale : fp32 [E, N, 1]
      w2_weight_chan_scale  : fp32 [E, K, 1]

    Requires K % 256 == 0 and N (= 2*I) % 16 == 0 (cutlass reorder constraint).
    """
    E, N, K = t.E, t.N, t.K
    I = N // 2
    assert K % 256 == 0, f"cutlass w4a8 requires K % 256 == 0 (got K={K})"
    assert I % 256 == 0, (
        f"cutlass w4a8 requires intermediate_size % 256 == 0 (got I={I}); "
        f"vLLM asserts this in CompressedTensorsW4A8Fp8MoEMethod.create_weights."
    )
    assert N % 16 == 0 and I % 16 == 0

    # Per-expert pack: [E, N, K] -> [E, N, K/8] int32 (K axis packed).
    w13_packed_list = []
    for e in range(E):
        # per-expert: raw shape [N, K], want to pack along K.
        # _cutlass_pack_int4_weight expects [K, N] -> [N, K/8].
        w13_packed_list.append(_cutlass_pack_int4_weight(w13_int8[e].t().contiguous()))
    w13_packed = torch.stack(w13_packed_list, dim=0)     # int32 [E, N, K/8]

    w2_packed_list = []
    for e in range(E):
        # per-expert: raw shape [K, I], want to pack along I.
        w2_packed_list.append(_cutlass_pack_int4_weight(w2_int8[e].t().contiguous()))
    w2_packed = torch.stack(w2_packed_list, dim=0)       # int32 [E, K, I/8]

    # Encode + reorder (kernel's expected internal layout).
    w13_reordered, b_strides_13 = ops.cutlass_encode_and_reorder_int4b_grouped(w13_packed)
    w2_reordered, b_strides_2 = ops.cutlass_encode_and_reorder_int4b_grouped(w2_packed)
    t.c_w13_packed = w13_reordered
    t.c_w2_packed = w2_reordered
    t.c_b_strides_13 = b_strides_13
    t.c_b_strides_2 = b_strides_2

    # Group scales: kernel wants (E, K/128, N) fp8 row-major (permute last 2 dims).
    # Real vLLM path converts bf16 group scales via convert_bf16_scales_to_fp8,
    # which also emits per-out-ch scales. For microbench we synthesize both
    # independently from the shared fp32 group scales (kernel-time is unaffected
    # by exact values as long as no NaNs / Infs occur).
    w13_group_fp8 = w13_scale_f32.to(torch.float8_e4m3fn)     # [E, N, K/128]
    w2_group_fp8 = w2_scale_f32.to(torch.float8_e4m3fn)       # [E, K, I/128]
    t.c_w13_group_scale = ops.cutlass_pack_scale_fp8(
        w13_group_fp8.permute(0, 2, 1).contiguous(),           # [E, K/128, N]
    )
    t.c_w2_group_scale = ops.cutlass_pack_scale_fp8(
        w2_group_fp8.permute(0, 2, 1).contiguous(),            # [E, I/128, K]
    )

    # Per-channel scales (fp32).
    t.c_w13_chan_scale = torch.rand((E, N, 1), dtype=torch.float32, device=DEV) * 0.02
    t.c_w2_chan_scale = torch.rand((E, K, 1), dtype=torch.float32, device=DEV) * 0.02


# ---------------------------------------------------------------------------
# Weight setup: cutlass fp8 grouped (torch.ops._C.cutlass_moe_mm)
# ---------------------------------------------------------------------------

def setup_cutlass_fp8(t: MoETensors) -> None:
    E, N, K = t.E, t.N, t.K
    I = N // 2
    torch.manual_seed(4567)
    w13_bf16 = torch.randn((E, K, N), device=DEV, dtype=torch.bfloat16) * 0.05
    w2_bf16 = torch.randn((E, I, K), device=DEV, dtype=torch.bfloat16) * 0.05
    t.cfp8_w13 = w13_bf16.to(torch.float8_e4m3fn)
    t.cfp8_w2 = w2_bf16.to(torch.float8_e4m3fn)
    t.cfp8_w13_scale = torch.rand((E, N), dtype=torch.float32, device=DEV) * 0.02
    t.cfp8_w2_scale = torch.rand((E, K), dtype=torch.float32, device=DEV) * 0.02


# ---------------------------------------------------------------------------
# Impl fn builders
# ---------------------------------------------------------------------------

def _dyn_quant_bf16_to_fp8_per_token(x_bf16: torch.Tensor):
    x = x_bf16.float()
    amax = x.abs().amax(dim=-1).clamp(min=1e-12)
    s = (amax / FP8_E4M3_MAX).to(torch.float32)
    q = (x / s.unsqueeze(-1)).to(torch.float8_e4m3fn)
    return q, s


def _dyn_quant_bf16_to_fp8_per_token_group(x_bf16: torch.Tensor, gs: int = 128):
    """W8A8 alpha: per-token-group-128 fp8 quantization."""
    M, K = x_bf16.shape
    assert K % gs == 0
    xg = x_bf16.view(M, K // gs, gs).float()
    amax = xg.abs().amax(dim=-1).clamp(min=1e-12)
    s = (amax / FP8_E4M3_MAX).to(torch.float32)
    q = (xg / s.unsqueeze(-1)).to(torch.float8_e4m3fn).view(M, K)
    return q, s


def make_alpha_w4a8_fn(t: MoETensors, tile_cfg: dict[str, int],
                       scaling_factor: float = 2.5) -> Callable | None:
    if t.a_w13_int4_pack is None:
        return None
    bm, bn = tile_cfg["block_m"], tile_cfg["block_n"]
    wn, st = tile_cfg["warp_n"], tile_cfg["stages"]

    x_q, x_scale = _dyn_quant_bf16_to_fp8_per_token(t.x)
    sorted_ids, exp_ids, n_post = moe_align_block_size(t.topk_ids, bm, t.E)
    out = torch.zeros_like(t.x)

    def _fn():
        torch.ops.alpha_moe.fused_moe_w4a8_up_down(
            x_q, x_scale,
            t.a_w13_int4_pack, t.a_w13_scale_f32,
            t.a_w2_int4_pack, t.a_w2_scale_f32,
            sorted_ids, exp_ids, n_post,
            t.topk_weights, out, t.top_k,
            bm, bn, wn, st, scaling_factor,
        )
    return _fn


def make_alpha_w8a8_fn(t: MoETensors, tile_cfg: dict[str, int],
                       scaling_factor: float = 2.5) -> Callable | None:
    if t.a_w13_fp8 is None:
        return None
    bm, bn = tile_cfg["block_m"], tile_cfg["block_n"]
    wn, st = tile_cfg["warp_n"], tile_cfg["stages"]

    x_q, x_scale = _dyn_quant_bf16_to_fp8_per_token_group(t.x)
    sorted_ids, exp_ids, n_post = moe_align_block_size(t.topk_ids, bm, t.E)
    out = torch.zeros_like(t.x)

    def _fn():
        torch.ops.alpha_moe.fused_moe_w8a8_up_down(
            x_q, x_scale,
            t.a_w13_fp8, t.a_w13_block_scale,
            t.a_w2_fp8, t.a_w2_block_scale,
            sorted_ids, exp_ids, n_post,
            t.topk_weights, out, t.top_k,
            bm, bn, wn, st, scaling_factor,
        )
    return _fn


def make_cutlass_w4a8_fn(t: MoETensors) -> Callable | None:
    if t.c_w13_packed is None:
        return None
    E, N, K = t.E, t.N, t.K
    I = N // 2
    Mt = t.M * t.top_k

    a1_fp8 = torch.randn((Mt, K), device=DEV).to(torch.float8_e4m3fn)
    a1_scale = torch.rand((Mt, 1), dtype=torch.float32, device=DEV) * 0.02

    ms_list = t.Ms_per_expert
    assert sum(ms_list) == Mt

    problem_sizes1 = torch.tensor([[N, m, K] for m in ms_list],
                                  dtype=torch.int32, device=DEV)
    problem_sizes2 = torch.tensor([[K, m, I] for m in ms_list],
                                  dtype=torch.int32, device=DEV)
    expert_offsets = torch.cat([
        torch.tensor([0], dtype=torch.int64),
        torch.cumsum(torch.tensor(ms_list, dtype=torch.int64), dim=0)[:-1],
    ]).to(device=DEV)
    a_strides1 = torch.full((E,), K, dtype=torch.int64, device=DEV)
    a_strides2 = torch.full((E,), I, dtype=torch.int64, device=DEV)
    c_strides1 = torch.full((E,), N, dtype=torch.int64, device=DEV)
    c_strides2 = torch.full((E,), K, dtype=torch.int64, device=DEV)
    s_strides1 = torch.zeros((E, 2), dtype=torch.int64, device=DEV)
    s_strides1[:, 0] = N
    s_strides2 = torch.zeros((E, 2), dtype=torch.int64, device=DEV)
    s_strides2[:, 0] = K

    mm1_out = torch.empty((Mt, N), dtype=torch.bfloat16, device=DEV)
    act_out = torch.empty((Mt, I), dtype=torch.bfloat16, device=DEV)
    quant_out = torch.empty((Mt, I), dtype=torch.float8_e4m3fn, device=DEV)
    mm2_out = torch.empty((Mt, K), dtype=torch.bfloat16, device=DEV)

    def _fn():
        ops.cutlass_w4a8_moe_mm(
            mm1_out, a1_fp8, t.c_w13_packed,
            a1_scale, t.c_w13_chan_scale, t.c_w13_group_scale,
            GROUP_SIZE, expert_offsets, problem_sizes1,
            a_strides1, t.c_b_strides_13, c_strides1, s_strides1,
        )
        torch.ops._C.silu_and_mul(act_out, mm1_out)
        a2q, a2_scale = ops.scaled_fp8_quant(
            act_out, None, use_per_token_if_dynamic=True, output=quant_out,
        )
        ops.cutlass_w4a8_moe_mm(
            mm2_out, a2q, t.c_w2_packed,
            a2_scale, t.c_w2_chan_scale, t.c_w2_group_scale,
            GROUP_SIZE, expert_offsets, problem_sizes2,
            a_strides2, t.c_b_strides_2, c_strides2, s_strides2,
        )
    return _fn


def make_cutlass_fp8_fn(t: MoETensors) -> Callable | None:
    """Build fp8 grouped MoE (up + swiglu + fp8 quant + down) using CUTLASS.

    Mirrors vLLM's run_cutlass_moe_fp8: uses swap_ab when Mt <= 64 and lets
    get_cutlass_moe_mm_problem_sizes_from_expert_offsets fill problem_sizes
    with the correct layout for the chosen swap_ab mode.

    Uses `ab_strides` (a and b share the same stride vector, as in vLLM), and
    the *up* GEMM output N is 2*I (== t.N in our convention) since the fused
    kernel does gate+up in one grouped GEMM.
    """
    if t.cfp8_w13 is None:
        return None
    E, N, K = t.E, t.N, t.K
    I = N // 2
    Mt = t.M * t.top_k

    a1_fp8 = torch.randn((Mt, K), device=DEV).to(torch.float8_e4m3fn)
    a1_scale = torch.rand((Mt, 1), dtype=torch.float32, device=DEV) * 0.02

    swap_ab = Mt <= 64
    # expert_first_token_offset has length E+1 (cumsum incl. 0 and total).
    # Op expects int64.
    ms_tensor = torch.tensor(t.Ms_per_expert, dtype=torch.int64, device=DEV)
    expert_first_token_offset = torch.cat([
        torch.zeros(1, dtype=torch.int64, device=DEV),
        torch.cumsum(ms_tensor, dim=0),
    ])
    problem_sizes1 = torch.empty((E, 3), dtype=torch.int32, device=DEV)
    problem_sizes2 = torch.empty((E, 3), dtype=torch.int32, device=DEV)
    ops.get_cutlass_moe_mm_problem_sizes_from_expert_offsets(
        expert_first_token_offset, problem_sizes1, problem_sizes2, N, K, swap_ab,
    )
    # For cutlass_moe_mm the offset arg is int64 slice of E entries (drop the
    # trailing total; matches vLLM's use of expert_first_token_offset[:-1]).
    expert_offsets = expert_first_token_offset[:-1].contiguous()

    # ab_strides: same buffer used for both A and B (vLLM convention).
    ab_strides1 = torch.full((E,), K, dtype=torch.int64, device=DEV)
    ab_strides2 = torch.full((E,), I, dtype=torch.int64, device=DEV)
    c_strides1 = torch.full((E,), N, dtype=torch.int64, device=DEV)
    c_strides2 = torch.full((E,), K, dtype=torch.int64, device=DEV)

    mm1_out = torch.empty((Mt, N), dtype=torch.bfloat16, device=DEV)
    act_out = torch.empty((Mt, I), dtype=torch.bfloat16, device=DEV)
    quant_out = torch.empty((Mt, I), dtype=torch.float8_e4m3fn, device=DEV)
    mm2_out = torch.empty((Mt, K), dtype=torch.bfloat16, device=DEV)

    def _fn():
        ops.cutlass_moe_mm(
            mm1_out, a1_fp8, t.cfp8_w13,
            a1_scale, t.cfp8_w13_scale,
            expert_offsets, problem_sizes1,
            ab_strides1, ab_strides1, c_strides1,
            True, True,     # per_act_token, per_out_ch
        )
        torch.ops._C.silu_and_mul(act_out, mm1_out)
        a2q, a2_scale = ops.scaled_fp8_quant(
            act_out, None, use_per_token_if_dynamic=True, output=quant_out,
        )
        ops.cutlass_moe_mm(
            mm2_out, a2q, t.cfp8_w2,
            a2_scale, t.cfp8_w2_scale,
            expert_offsets, problem_sizes2,
            ab_strides2, ab_strides2, c_strides2,
            True, True,
        )
    return _fn


# ---------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------

@dataclass
class ImplRegistry:
    alpha_w4a8: bool = True
    alpha_w8a8: bool = True
    cutlass_w4a8: bool = True
    cutlass_fp8: bool = True

    def apply_skip(self, skips: list[str]) -> None:
        for name in skips:
            if not hasattr(self, name):
                raise ValueError(f"Unknown impl to skip: {name}")
            setattr(self, name, False)


def _config_path(configs_dir: Path, E: int, N: int, K: int,
                 quant: str) -> Path:
    suffix = "_w4a8" if quant == "w4a8" else ""
    return configs_dir / f"moe_jit_{E}_{N}_{K}{suffix}.json"


def _load_tile_cfg(cfg_path: Path, M: int) -> dict[str, int] | None:
    if not cfg_path.exists():
        return None
    return get_best_config(str(cfg_path), M)


def _cfg_str(cfg: dict[str, int]) -> str:
    return f"bm{cfg['block_m']}/bn{cfg['block_n']}/wn{cfg['warp_n']}/st{cfg['stages']}"


# Global list a running bench_one_shape appends to so that if a CUDA context
# error aborts the shape mid-flight (e.g. a kernel writes OOB and poisons the
# next impl), the driver's `run()` wrapper can still recover the partial
# timers instead of losing everything.
_partial_timers_on_abort: list = []


def bench_one_shape(E: int, N: int, K: int, top_k: int, Ms: list[int],
                    reg: ImplRegistry, configs_dir: Path,
                    balancedness: float, min_run_time: float,
                    scaling_factor: float, label: str,
                    min_per_expert: int = 0) -> list:
    print(f"\n==> shape E={E} N={N} K={K} top_k={top_k}")
    I = N // 2
    print(f"    I (per-partition) = {I}")
    cfg_w4a8_path = _config_path(configs_dir, E, N, K, "w4a8")
    cfg_w8a8_path = _config_path(configs_dir, E, N, K, "w8a8")
    print(f"    alpha w4a8 tile cfg: {cfg_w4a8_path} (exists={cfg_w4a8_path.exists()})")
    print(f"    alpha w8a8 tile cfg: {cfg_w8a8_path} (exists={cfg_w8a8_path.exists()})")

    # Build the shared int8 int4 data + fp32 group scales ONCE per shape.
    # Both alpha_w4a8 and cutlass_w4a8 consume this so their weights encode the
    # same numerical values (just under different packings).
    if reg.alpha_w4a8 or reg.cutlass_w4a8:
        torch.manual_seed(1234)
        w13_int8 = torch.randint(-7, 8, (E, N, K), dtype=torch.int8, device=DEV)
        w2_int8 = torch.randint(-7, 8, (E, K, I), dtype=torch.int8, device=DEV)
        w13_scale_f32 = (
            torch.rand((E, N, K // GROUP_SIZE), dtype=torch.float32, device=DEV)
            * 0.01 + 0.001
        )
        w2_scale_f32 = (
            torch.rand((E, K, I // GROUP_SIZE), dtype=torch.float32, device=DEV)
            * 0.01 + 0.001
        )
    else:
        w13_int8 = w2_int8 = w13_scale_f32 = w2_scale_f32 = None  # type: ignore

    t = MoETensors(M=0, E=E, N=N, K=K, top_k=top_k)
    if reg.alpha_w4a8:
        setup_alpha_w4a8(t, w13_int8, w2_int8, w13_scale_f32, w2_scale_f32)
    if reg.alpha_w8a8:
        setup_alpha_w8a8(t)
    if reg.cutlass_w4a8:
        try:
            setup_cutlass_w4a8(t, w13_int8, w2_int8, w13_scale_f32, w2_scale_f32)
        except AssertionError as e:
            print(f"    cutlass_w4a8 disabled for this shape: {e}")
            reg.cutlass_w4a8 = False
    if reg.cutlass_fp8:
        setup_cutlass_fp8(t)

    # Free intermediate int8 buffers now that packed forms are built.
    del w13_int8, w2_int8, w13_scale_f32, w2_scale_f32
    torch.cuda.empty_cache()

    timers = []
    for M in Ms:
        sub_label = f"M={M:>5d}"
        topk_ids, topk_weights, Ms_per_expert = build_routing(
            M, E, top_k, balancedness=balancedness,
            min_per_expert=min_per_expert,
        )
        t.M = M
        t.topk_ids = topk_ids
        t.topk_weights = topk_weights
        t.Ms_per_expert = Ms_per_expert
        t.x = torch.empty((M, K), dtype=torch.bfloat16, device=DEV).normal_(0, 0.05)

        # --- alpha w4a8 ---
        if reg.alpha_w4a8:
            cfg = _load_tile_cfg(cfg_w4a8_path, M)
            if cfg is None:
                print(f"    [M={M}] alpha_w4a8 skipped (no tile cfg)")
            else:
                fn = make_alpha_w4a8_fn(t, cfg, scaling_factor)
                try:
                    fn()
                    torch.cuda.synchronize()
                    print(f"    [M={M}] alpha_w4a8 tile={_cfg_str(cfg)}")
                    timers.append(bench_fn(
                        label, sub_label, "alpha w4a8 fused",
                        fn, min_run_time=min_run_time,
                    ))
                    _partial_timers_on_abort.append(timers[-1])
                except Exception as e:
                    print(f"    [M={M}] alpha_w4a8 ERROR: {e}")

        # --- alpha w8a8 ---
        if reg.alpha_w8a8:
            cfg = _load_tile_cfg(cfg_w8a8_path, M)
            if cfg is None:
                print(f"    [M={M}] alpha_w8a8 skipped (no tile cfg)")
            else:
                fn = make_alpha_w8a8_fn(t, cfg, scaling_factor)
                try:
                    fn()
                    torch.cuda.synchronize()
                    print(f"    [M={M}] alpha_w8a8 tile={_cfg_str(cfg)}")
                    timers.append(bench_fn(
                        label, sub_label, "alpha w8a8 fused",
                        fn, min_run_time=min_run_time,
                    ))
                    _partial_timers_on_abort.append(timers[-1])
                except Exception as e:
                    print(f"    [M={M}] alpha_w8a8 ERROR: {e}")

        # --- cutlass w4a8 ---
        if reg.cutlass_w4a8:
            try:
                fn = make_cutlass_w4a8_fn(t)
                fn()
                torch.cuda.synchronize()
                timers.append(bench_fn(
                    label, sub_label, "cutlass w4a8 grouped",
                    fn, min_run_time=min_run_time,
                ))
                _partial_timers_on_abort.append(timers[-1])
            except Exception as e:
                print(f"    [M={M}] cutlass_w4a8 ERROR: {e}")

        # --- cutlass fp8 ---
        if reg.cutlass_fp8:
            try:
                fn = make_cutlass_fp8_fn(t)
                fn()
                torch.cuda.synchronize()
                timers.append(bench_fn(
                    label, sub_label, "cutlass fp8 grouped",
                    fn, min_run_time=min_run_time,
                ))
                _partial_timers_on_abort.append(timers[-1])
            except Exception as e:
                print(f"    [M={M}] cutlass_fp8 ERROR: {e}")

    return timers


def _run_isolated_per_impl(args) -> None:
    """Fork one subprocess per (impl, M) combo.

    Every CUDA-context corruption we've seen from a buggy kernel poisons the
    whole process, so per-impl isolation isn't enough when multiple Ms are
    swept: the first crashing (impl, M) kills the rest of the impls Ms in
    that subprocess. Going down to per-(impl, M) subprocesses is the
    simplest way to keep the merged table complete.
    """
    import subprocess
    import tempfile

    all_impls = ["alpha_w4a8", "alpha_w8a8", "cutlass_w4a8", "cutlass_fp8"]
    enabled = [i for i in all_impls if i not in args.skip]
    print(f"[isolate] launching one subprocess per (impl, M) combo. "
          f"impls={enabled}  Ms={args.Ms}")

    merged_timers = []
    with tempfile.TemporaryDirectory() as td:
        for impl in enabled:
            skips = [i for i in all_impls if i != impl]
            for M in args.Ms:
                json_out = Path(td) / f"{impl}_M{M}.json"
                cmd = [
                    sys.executable, __file__,
                    "--Ms", str(M),
                    "--top-k", str(args.top_k),
                    "--balancedness", str(args.balancedness),
                    "--min-per-expert", str(args.min_per_expert),
                    "--min-run-time", str(args.min_run_time),
                    "--scaling-factor", str(args.scaling_factor),
                    "--configs-dir", args.configs_dir,
                    "--json-out", str(json_out),
                ]
                for s in skips:
                    cmd += ["--skip", s]
                if args.cmd == "shape":
                    cmd += ["shape", "--E", str(args.E), "--N", str(args.N),
                            "--K", str(args.K)]
                else:
                    cmd += ["model_bench", "--model", args.model,
                            "--tp", str(args.tp)]
                print(f"\n[isolate] === {impl} M={M} ===")
                subprocess.run(cmd,
                               cwd=str(Path(__file__).resolve().parent.parent),
                               env={**os.environ, "PYTHONPATH": "."},
                               capture_output=False)
                if json_out.exists():
                    with open(json_out) as f:
                        rows = json.load(f)
                    from torch.utils.benchmark import Measurement, TaskSpec
                    for row in rows:
                        m = Measurement(
                            number_per_run=1,
                            raw_times=[row["median_us"] * 1e-6],
                            task_spec=TaskSpec(
                                stmt="fn()", setup="", global_setup="",
                                label=row["label"], sub_label=row["sub_label"],
                                description=row["description"], env=None,
                                num_threads=1,
                            ),
                        )
                        merged_timers.append(m)

    if merged_timers:
        print("\n\n=== Merged Results ===")
        print_timers(merged_timers)
        if args.json_out:
            rows = [{
                "label": tm.label, "sub_label": tm.sub_label,
                "description": tm.description,
                "median_us": tm.median * 1e6,
            } for tm in merged_timers]
            out_path = Path(args.json_out)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            with open(out_path, "w") as f:
                json.dump(rows, f, indent=2)
            print(f"\nwrote merged JSON: {out_path}")


def run(args) -> None:
    if args.isolate:
        _run_isolated_per_impl(args)
        return

    reg = ImplRegistry()
    if args.skip:
        reg.apply_skip(args.skip)

    configs_dir = Path(args.configs_dir).expanduser().resolve()
    print(f"configs dir: {configs_dir}")

    if args.cmd == "shape":
        shapes = [(args.E, args.N, args.K, args.top_k)]
    else:  # model_bench
        if args.model not in MODEL_SHAPES:
            raise SystemExit(f"unknown model {args.model!r}. "
                             f"available: {list(MODEL_SHAPES)}")
        model_map = MODEL_SHAPES[args.model]
        if args.tp not in model_map:
            raise SystemExit(f"model {args.model} has no TP={args.tp}. "
                             f"available TP: {list(model_map)}")
        shapes = [model_map[args.tp]]

    all_timers = []
    for E, N, K, top_k in shapes:
        try:
            timers = bench_one_shape(
                E=E, N=N, K=K, top_k=top_k, Ms=args.Ms, reg=reg,
                configs_dir=configs_dir, balancedness=args.balancedness,
                min_run_time=args.min_run_time,
                scaling_factor=args.scaling_factor,
                label=f"moe-mlp E{E}-N{N}-K{K}-tk{top_k}",
                min_per_expert=args.min_per_expert,
            )
        except Exception as e:
            print(f"\n!! bench_one_shape aborted for E={E} N={N} K={K}: {e}",
                  file=sys.stderr)
            timers = _partial_timers_on_abort
        all_timers.extend(timers)
        if timers:
            print(f"\n=== Results  E={E} N={N} K={K} top_k={top_k} ===")
            print_timers(timers)

    if args.json_out and all_timers:
        rows = [{
            "label": tm.label,
            "sub_label": tm.sub_label,
            "description": tm.description,
            "median_us": tm.median * 1e6,
        } for tm in all_timers]
        out_path = Path(args.json_out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w") as f:
            json.dump(rows, f, indent=2)
        print(f"\nwrote JSON: {out_path}")


def main():
    p = argparse.ArgumentParser(
        description="Compare alpha-moe (w4a8/w8a8 fused) vs vLLM CUTLASS grouped MoE.",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    p.add_argument("--Ms", type=int, nargs="+",
                   default=[1, 4, 16, 32, 128, 512, 1024, 4096, 16384],
                   help="Token counts to sweep (per forward, before top_k).")
    p.add_argument("--top-k", type=int, default=8)
    p.add_argument("--balancedness", type=float, default=0.7,
                   help="1.0 = uniform routing, 0.0 = all-to-one.")
    p.add_argument("--min-per-expert", type=int, default=1,
                   help="Guarantee at least this many tokens per expert in the "
                        "per-expert accounting fed to CUTLASS grouped GEMM. "
                        "Some CUTLASS schedules don't tolerate m=0 experts. "
                        "Set 0 to disable (may cause CUDA errors).")
    p.add_argument("--min-run-time", type=float, default=1.0,
                   help="torch.utils.benchmark min run time (s).")
    p.add_argument("--scaling-factor", type=float, default=2.5,
                   help="Alpha kernels' scaling_factor arg (matches production).")
    p.add_argument("--configs-dir",
                   default=str(Path(__file__).resolve().parent.parent / "configs"))
    p.add_argument("--skip", action="append", default=[],
                   choices=["alpha_w4a8", "alpha_w8a8",
                            "cutlass_w4a8", "cutlass_fp8"],
                   help="Impls to disable (may repeat, e.g. --skip alpha_w8a8 --skip cutlass_fp8).")
    p.add_argument("--json-out", default=None,
                   help="Optional path to dump measurements as JSON.")
    p.add_argument("--isolate", action="store_true",
                   help="Run each impl in a separate subprocess. Use this if "
                        "a buggy kernel corrupts the CUDA context and prevents "
                        "later impls from running.")

    sub = p.add_subparsers(dest="cmd", required=True)

    shape_p = sub.add_parser("shape", help="Bench a single (E, N, K, top_k).")
    shape_p.add_argument("--E", type=int, required=True)
    shape_p.add_argument("--N", type=int, required=True,
                         help="2 * intermediate_size_per_partition.")
    shape_p.add_argument("--K", type=int, required=True, help="hidden_size.")

    model_p = sub.add_parser("model_bench", help="Bench a predefined model shape.")
    model_p.add_argument("--model", required=True, choices=list(MODEL_SHAPES),
                         help="Model config key.")
    model_p.add_argument("--tp", type=int, required=True,
                         help="Tensor parallel degree.")

    args = p.parse_args()
    run(args)


if __name__ == "__main__":
    main()
