import json
import functools
import torch


# ============================================================================
# INT4 packing / unpacking utilities
# ============================================================================


def pack_int4(weight_int8: torch.Tensor) -> torch.Tensor:
    """Pack int8 tensor (values in [-8, 7]) into uint8 (2 nibbles per byte).

    Input:  [..., K] int8, K must be even
    Output: [..., K//2] uint8
    Packing: low nibble = even index, high nibble = odd index
    """
    assert weight_int8.dtype == torch.int8
    assert weight_int8.shape[-1] % 2 == 0
    K = weight_int8.shape[-1]
    w = weight_int8.view(*weight_int8.shape[:-1], K // 2, 2)
    low = w[..., 0].to(torch.uint8) & 0x0F
    high = (w[..., 1].to(torch.uint8) & 0x0F) << 4
    return (high | low).contiguous()


def unpack_int4(packed: torch.Tensor) -> torch.Tensor:
    """Unpack uint8 (2 nibbles per byte) back to int8.

    Input:  [..., K//2] uint8
    Output: [..., K] int8, values in [-8, 7]
    """
    low = (packed & 0x0F).to(torch.int8)
    high = ((packed >> 4) & 0x0F).to(torch.int8)
    # Sign extend: if bit 3 is set, value is negative (two's complement)
    low = torch.where(low >= 8, low - 16, low)
    high = torch.where(high >= 8, high - 16, high)
    return torch.stack([low, high], dim=-1).reshape(
        *packed.shape[:-1], packed.shape[-1] * 2
    )


def interleave_tensor(tensor, rep=8):
    """Interleave first and second halves of N dimension (for SwiGLU layout).

    For W4A8 UP weight ``w1`` shaped ``[E, N, K/2]`` (N = 2 * I = gate||up),
    use ``rep=8``: every 8 rows of gate are followed by 8 rows of up. The
    kernel relies on this layout to fuse SwiGLU inside the WGMMA fragment
    (see kernel ``wg_start = (warp_id/4) * 4 * BN`` mapping).

    The same interleave MUST be applied to the matching per-row scale
    tensor ``w1_scale`` of shape ``[E, N, K/128]`` so that the per-lane
    scale fetch lines up with the per-lane weight row.
    """
    M, N, K = tensor.shape
    first_half = tensor[:, : (N // 2), :]
    second_half = tensor[:, (N // 2) :, :]
    first_chunks = first_half.view(M, (N // (2 * rep)), rep, K)
    second_chunks = second_half.view(M, (N // (2 * rep)), rep, K)
    interleaved = torch.stack([first_chunks, second_chunks], dim=2)
    result = interleaved.view(M, N, K)
    return result.contiguous()


@functools.lru_cache()
def get_best_config(path: str, n_tokens: int):
    with open(path, "r") as f:
        best_conf = json.load(f)
    dist = float("inf")
    ret = None
    for nt, val in best_conf.items():
        if abs(int(nt) - n_tokens) < dist:
            dist = abs(int(nt) - n_tokens)
            ret = val
    return ret
