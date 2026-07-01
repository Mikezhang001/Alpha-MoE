"""Offline verification of weights/scales dumped from vLLM integration vs
alpha-moe ground-truth reference.

Given a `.pt` blob saved by `vllm_integration.py` (under
ALPHA_MOE_DEBUG_DUMP=...), this script:

  1. Loads the kernel-format weights (uint8 packed + fp32 scales) that
     vllm_integration produced.
  2. UNPACKS them back to int8 + fp32 (de-interleave + unpack_int4) so we
     have ground-truth per-expert dequant weights.
  3. Builds a synthetic (M, K) input + topk routing.
  4. Runs the alpha-moe kernel on the dumped layout.
  5. Runs the pure-PyTorch reference (reference_moe_w4a8) on the unpacked
     int8 + fp32 weights.
  6. Compares cosine + max diff (same thresholds as
     test_moe_correctness_w4a8.py).

A failure here means the layout produced by `process_weights_after_loading`
in `vllm_integration.py` does NOT match what the alpha-moe kernel expects.
This isolates the bug from any vLLM runtime issue.

Usage:
    # Step 1 (one-time): produce a dump from vllm by starting it with
    #     ALPHA_MOE_DEBUG_DUMP=/tmp/w4a8_dump.pt
    #     ALPHA_MOE_DEBUG_DUMP_EXIT=1     # exit right after dumping
    #     vllm serve <MODEL> --tensor-parallel-size 8 ...
    #   vllm_integration.py writes /tmp/w4a8_dump.pt with the kernel-format
    #   weights of the first MoE layer to enter process_weights_after_loading.
    #
    # Step 2: run the verifier (single-GPU, no vllm serve needed):
    #     python test/verify_dump_vs_reference.py --dump /tmp/w4a8_dump.pt
    #
    # If vllm is not in the current venv, override its location via:
    #     --vllm-path /path/to/vllm-source-checkout
    #     $ALPHA_MOE_VLLM_PATH=/path/to/vllm-source-checkout
    #
    # Prereqs (all satisfied if install_alpha_moe_for_vllm.sh completed):
    #   - venv has vllm importable
    #   - alpha_moe (.so) + alpha_moe_python are pip-editable-installed
    #     (pip's .pth auto-attaches BUILD_DIR to sys.path; no manual
    #      PYTHONPATH needed since we `import torch` before `import alpha_moe`
    #      which brings libtorch/libc10 into the process)
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path


def _resolve_vllm(cli_path: str | None) -> None:
    """Locate vLLM using a 3-tier lookup, most-implicit first:

      1. `import vllm` from the current interpreter (venv / site-packages)
      2. `--vllm-path` CLI arg (highest explicit priority)
      3. `$ALPHA_MOE_VLLM_PATH` env var

    Fails with an actionable error listing all three options. No hardcoded
    machine-specific paths (previously this script fell back to
    /root/workspace/vllm which only existed on one dev box).
    """
    # 1. Already importable? Use it (respects the venv the user is in).
    try:
        import vllm  # noqa: F401
        return
    except ImportError:
        pass

    # 2. Explicit CLI arg wins over env var.
    explicit = cli_path or os.environ.get("ALPHA_MOE_VLLM_PATH")
    if explicit:
        p = Path(explicit).expanduser().resolve()
        if not p.is_dir():
            raise SystemExit(f"[verify] vllm path does not exist: {p}")
        sys.path.insert(0, str(p))
        try:
            import vllm  # noqa: F401
            return
        except ImportError as exc:
            raise SystemExit(
                f"[verify] added {p} to sys.path but 'import vllm' still failed: {exc}"
            ) from exc

    # 3. Nothing worked — actionable error.
    raise SystemExit(
        "[verify] cannot import vllm. Try one of:\n"
        "  1. activate a venv where vllm is installed (`pip install vllm`)\n"
        "  2. pass --vllm-path /path/to/vllm-source-checkout\n"
        "  3. export ALPHA_MOE_VLLM_PATH=/path/to/vllm-source-checkout"
    )


# Parse just --vllm-path first so we can resolve vllm before the top-level
# `from vllm...` imports below. The full argparse re-runs in main().
_boot = argparse.ArgumentParser(add_help=False)
_boot.add_argument("--vllm-path", default=None)
_boot_args, _ = _boot.parse_known_args()
_resolve_vllm(_boot_args.vllm_path)

import torch

import alpha_moe  # noqa: F401 — registers torch.ops.alpha_moe.*
from alpha_moe_python.utils import (
    pack_int4,
    unpack_int4,
    interleave_tensor,
)
from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
    moe_align_block_size,
)

# Pull the reference implementation directly from the existing test file.
sys.path.insert(0, str(Path(__file__).parent))
from test_moe_correctness_w4a8 import (  # type: ignore
    reference_moe_w4a8,
    FP8_E4M3_MAX,
)

DEV = "cuda:0"


# ---------------------------------------------------------------------------
# Inverse of `interleave_tensor(rep=8)`: rebuild [E, N, K] with first half =
# gate, second half = up. The forward op (in utils.py) does:
#   first  = tensor[:, :N//2, :]       (= gate)
#   second = tensor[:, N//2:, :]       (= up)
#   stack  -> [E, N//(2*rep), 2, rep, K] -> view [E, N, K]
# So in the interleaved layout, rows are laid out as
#   [g0..g7, u0..u7, g8..g15, u8..u15, ...]
# We invert by reshaping [E, N//(2*rep), 2, rep, K], then splitting on axis 2.
# ---------------------------------------------------------------------------
def deinterleave_tensor(t: torch.Tensor, rep: int = 8) -> torch.Tensor:
    E, N, K = t.shape
    assert N % (2 * rep) == 0, f"N={N} not divisible by 2*rep={2*rep}"
    blocks = t.view(E, N // (2 * rep), 2, rep, K)
    gate = blocks[:, :, 0, :, :].reshape(E, N // 2, K)
    up = blocks[:, :, 1, :, :].reshape(E, N // 2, K)
    return torch.cat([gate, up], dim=1).contiguous()


def _self_test_deinterleave():
    """Round-trip sanity: deinterleave(interleave(x)) == x."""
    torch.manual_seed(0)
    x = torch.randn(2, 32, 4, device=DEV)
    y = interleave_tensor(x, rep=8)
    z = deinterleave_tensor(y, rep=8)
    assert torch.allclose(x, z), "deinterleave round-trip failed!"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", required=True, help="Path to .pt blob from vllm_integration ALPHA_MOE_DEBUG_DUMP.")
    ap.add_argument("--vllm-path", default=None,
                    help="Optional path to a vllm source checkout (overrides "
                         "$ALPHA_MOE_VLLM_PATH). Only needed if 'import vllm' "
                         "does not work in the current venv.")
    ap.add_argument("--num-tokens", type=int, default=32)
    ap.add_argument("--top-k", type=int, default=4)  # v17 uses top-10 but
                                                     # smaller is fine for diff
    ap.add_argument("--block-m", type=int, default=16)
    ap.add_argument("--bn", type=int, default=32)
    ap.add_argument("--wn", type=int, default=8)
    ap.add_argument("--stages", type=int, default=4)
    ap.add_argument("--cosine-threshold", type=float, default=0.99)
    ap.add_argument("--max-diff-threshold", type=float, default=0.5)
    args = ap.parse_args()

    _self_test_deinterleave()
    print("[verify] deinterleave round-trip OK")

    blob = torch.load(args.dump, map_location=DEV)
    w13_u8_il = blob["w13_packed_u8_interleaved"].to(DEV)
    w13_scale_f32_il = blob["w13_scale_f32_interleaved"].to(DEV)
    w2_u8 = blob["w2_packed_u8"].to(DEV)
    w2_scale_f32 = blob["w2_scale_f32"].to(DEV)
    E = int(blob["global_num_experts"])
    K = int(blob["hidden_size"])
    I = int(blob["intermediate_size_per_partition"])
    N = 2 * I
    print(
        f"[verify] dump: E={E} K(hidden)={K} I_per_partition={I} N(2*I)={N}\n"
        f"         w13_kernel={tuple(w13_u8_il.shape)} dtype={w13_u8_il.dtype}\n"
        f"         w13_scale ={tuple(w13_scale_f32_il.shape)} dtype={w13_scale_f32_il.dtype}\n"
        f"         w2_kernel ={tuple(w2_u8.shape)} dtype={w2_u8.dtype}\n"
        f"         w2_scale  ={tuple(w2_scale_f32.shape)} dtype={w2_scale_f32.dtype}"
    )

    # ---- Recover ground-truth int8 + fp32 scales by inverting the kernel
    #      layout transformations. This is what `reference_moe_w4a8` expects.
    w13_u8 = deinterleave_tensor(w13_u8_il, rep=8)  # uint8 [E, N, K/2]
    w13_int8 = unpack_int4(w13_u8)                   # int8  [E, N, K]
    w13_scale_f32 = deinterleave_tensor(w13_scale_f32_il, rep=8)  # fp32 [E, N, K/128]

    w2_int8 = unpack_int4(w2_u8)                     # int8 [E, K, I]
    # w2_scale is NOT interleaved; just use as-is.

    print(
        f"[verify] recovered: w13_int8={tuple(w13_int8.shape)} "
        f"w13_scale={tuple(w13_scale_f32.shape)} "
        f"w2_int8={tuple(w2_int8.shape)} w2_scale={tuple(w2_scale_f32.shape)}"
    )
    print(
        f"[verify] sanity:  w13_int8 range=[{int(w13_int8.min())},{int(w13_int8.max())}] "
        f"w2_int8 range=[{int(w2_int8.min())},{int(w2_int8.max())}]"
    )

    # ---- Build synthetic input + routing.
    M = args.num_tokens
    top_k = args.top_k
    torch.manual_seed(7)
    x = torch.randn(M, K, dtype=torch.bfloat16, device=DEV) * 0.1
    topk_ids = torch.randint(0, E, (M, top_k), dtype=torch.int32, device=DEV)
    topk_weights = torch.nn.functional.softmax(
        torch.randn(M, top_k, dtype=torch.float32, device=DEV), dim=-1
    )

    # ---- Run alpha-moe kernel on the DUMP-format weights (as-is).
    x_fp = x.float()
    amax = x_fp.abs().amax(dim=-1).clamp(min=1e-12)
    x_scale = (amax / FP8_E4M3_MAX).to(torch.float32)
    x_q = (x_fp / x_scale.unsqueeze(-1)).to(torch.float8_e4m3fn)

    sorted_ids, exp_ids, n_post = moe_align_block_size(topk_ids, args.block_m, E)
    out_kernel = torch.zeros_like(x)
    torch.ops.alpha_moe.fused_moe_w4a8_up_down(
        x_q, x_scale,
        w13_u8_il, w13_scale_f32_il,
        w2_u8, w2_scale_f32,
        sorted_ids, exp_ids, n_post,
        topk_weights, out_kernel, top_k,
        args.block_m, args.bn, args.wn, args.stages, 1.0,
    )

    # ---- Run reference on the recovered int8 + fp32.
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
    print(
        f"\n[verify] M={M} top_k={top_k} cfg=bm{args.block_m}/bn{args.bn}/"
        f"wn{args.wn}/st{args.stages}\n"
        f"         cosine        = {cos:.6f}\n"
        f"         mean |diff|   = {mean_d:.6f}\n"
        f"         max  |diff|   = {max_d:.6f}\n"
        f"         kernel sample = {a[0, :4].tolist()}\n"
        f"         ref    sample = {b[0, :4].tolist()}"
    )
    ok = (cos > args.cosine_threshold) and (max_d < args.max_diff_threshold)
    print(f"[verify] {'PASS' if ok else 'FAIL'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
