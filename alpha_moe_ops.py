import torch
import alpha_moe


@torch.library.register_fake("alpha_moe::fused_moe_w8a8_up_down")
def fused_moe_w8a8_up_down_abstract(
    x: torch.Tensor,
    x_scale: torch.Tensor,
    w: torch.Tensor,
    w_scale: torch.Tensor,
    w2: torch.Tensor,
    w2_scale: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    topk_weights: torch.Tensor,
    out: torch.Tensor,
    top_k: int,
    block_m: int,
    block_n: int,
    warp_n: int,
    stages: int,
    scaling_factor: float,
) -> torch.Tensor:
    return out


def fused_moe_w8a8_up_down(
    x: torch.Tensor,
    x_scale: torch.Tensor,
    w: torch.Tensor,
    w_scale: torch.Tensor,
    w2: torch.Tensor,
    w2_scale: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    topk_weights: torch.Tensor,
    out: torch.Tensor,
    top_k: int,
    block_m: int,
    block_n: int,
    warp_n: int,
    stages: int,
    scaling_factor: float,
) -> torch.Tensor:
    """
    Args:
        x: Input tensor [M, K] in FP8 format
        x_scale: Per-token scale factors for x
        w: First weight matrix [num_experts, N, K] in FP8 format (up projection)
        w_scale: Scale factors for w
        w2: Second weight matrix [num_experts, K, N//2] in FP8 format (down projection)
        w2_scale: Scale factors for w2
        sorted_token_ids: Sorted token indices
        expert_ids: Expert indices for each block
        num_tokens_post_padded: Number of tokens after padding
        topk_weights: Weights for top-k experts per token
        out: Pre-allocated output tensor [M, K] in BF16 format (modified in-place, must be initialized to zeros)
        top_k: Number of top experts per token
        block_m: Tuning parameter: Block size in M dimension
        block_n: Tuning parameter: Block size in N dimension
        warp_n: Tuning parameter: Number of warps in N dimension
        stages: Tuning parameter: Pipeline stages
        scaling_factor: Scaling factor for the output

    Returns:
        Output tensor (same as `out` parameter) - modified in-place
    """
    return torch.ops.alpha_moe.fused_moe_w8a8_up_down(
        x,
        x_scale,
        w,
        w_scale,
        w2,
        w2_scale,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        topk_weights,
        out,
        top_k,
        block_m,
        block_n,
        warp_n,
        stages,
        scaling_factor,
    )


@torch.library.register_fake("alpha_moe::fused_moe_w4a8_up_down")
def fused_moe_w4a8_up_down_abstract(
    x: torch.Tensor,
    x_scale: torch.Tensor,
    w: torch.Tensor,  # [num_experts, N, K/2] uint8 (INT4 packed)
    w_scale: torch.Tensor,
    w2: torch.Tensor,
    w2_scale: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    topk_weights: torch.Tensor,
    out: torch.Tensor,
    top_k: int,
    block_m: int,
    block_n: int,
    warp_n: int,
    stages: int,
    scaling_factor: float,
) -> torch.Tensor:
    return out


def fused_moe_w4a8_up_down(
    x: torch.Tensor,
    x_scale: torch.Tensor,
    w: torch.Tensor,
    w_scale: torch.Tensor,
    w2: torch.Tensor,
    w2_scale: torch.Tensor,
    sorted_token_ids: torch.Tensor,
    expert_ids: torch.Tensor,
    num_tokens_post_padded: torch.Tensor,
    topk_weights: torch.Tensor,
    out: torch.Tensor,
    top_k: int,
    block_m: int,
    block_n: int,
    warp_n: int,
    stages: int,
    scaling_factor: float,
) -> torch.Tensor:
    """
    w4a8 variant: Both UP and DOWN projections use INT4 packed weights.

    Quantization paradigm (post W4A8_PER_ROW_PER_TOKEN migration):
        - weight: per-row, K-group-128         (matches cutlass / v17_w4a8_rtn)
        - activation x:    per-token           (1 scalar per row, NOT per-128-group)
        - intermediate (SwiGLU output): per-token (computed inside kernel)

    Args:
        x:        Input tensor                [M, K]               fp8_e4m3
        x_scale:  Per-token scale of x        [M]                  fp32
        w:        UP weight INT4-packed       [E, N, K/2]          uint8
                  N is gate||up concatenated and interleaved every rep=8
                  rows along the N axis (use ``interleave_tensor(w, rep=8)``).
        w_scale:  UP weight scale (per-row,   [E, N, K/128]        fp32
                  K-group-128). MUST be interleaved with the same rep=8
                  schedule as ``w``.
        w2:       DOWN weight INT4-packed     [E, K, (N/2)/2]      uint8
        w2_scale: DOWN weight scale (per-row, [E, K, (N/2)/128]    fp32
                  K-group-128). NO interleaving (no SwiGLU on DOWN).
        sorted_token_ids:        Sorted token indices             int32
        expert_ids:              Expert id per BM-block           int32
        num_tokens_post_padded:  Number of tokens after padding   int32
        topk_weights: Per-token expert weights  [M, top_k]        fp32
        out:      Output (in-place)             [M, K]            bf16  (zeroed)
        top_k:    Number of active experts per token
        block_m, block_n, warp_n, stages: tuning parameters
        scaling_factor: optional global output scaling

    Hardware constraints:
        * K % 256 == 0   (DOWN-stage tile BN2 = 256 along output K)
        * N % (block_n * warp_n) == 0
        * WN*BN/2 == 128 (BK2 must equal one K2-group of 128 columns)
    """
    return torch.ops.alpha_moe.fused_moe_w4a8_up_down(
        x,
        x_scale,
        w,
        w_scale,
        w2,
        w2_scale,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        topk_weights,
        out,
        top_k,
        block_m,
        block_n,
        warp_n,
        stages,
        scaling_factor,
    )


__all__ = ["fused_moe_w8a8_up_down", "fused_moe_w4a8_up_down"]
