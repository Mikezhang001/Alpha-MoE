This is a package containing a code for a fused Mixture of Experts megakernel tailored for TP servings of MoE models. It provides an interface
that is compatible with how MoE layers are implemented inside vLLM and SGLang

# Installation

```
git clone https://github.com/Aleph-Alpha/Alpha-MoE.git
cd Alpha-MoE
pip install -e . --no-build-isolation
```

# Usage

##
Alpha MoE provides torch bindings as well as an interface for them inside `alpha_moe_ops.py` 

```Py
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
```

Note that the output tensor must be zero initialized

Parameters `block_m`, `block_n`, `warp_n` and `stages` are configuration parameters that influence the speed of the kernel. Fused-MoE provides a script
that can search them for you.

## Finding optimal configurations

For finding optimal configurations you can use `jit_moe.py` script with the shapes your model uses:

```
python jit_moe.py --E 512 --N 256 --K 2048 --no-shared-expert --out-file moe_jit.json
```

For performance comparisons against SGLang you can later run `test/test_moe_performance.py` with the same parameters

We also provide an utils that can help find the optimal configuration for current num_input_tokens. With the script installed the invocation can look like this:

```py
M = num_tokens
local_conf = get_best_config(os.getenv("ALPHA_MOE_CONFIG"), M)
block_m = local_conf["block_m"]
bn = local_conf["block_n"]
wn = local_conf["warp_n"]
stages = local_conf["stages"]
A, A_scale = sglang_per_token_group_quant_fp8(hidden_states, block_shape[1])
hidden_states.zero_()

torch.ops.alpha_moe.fused_moe_w8a8_up_down(A, A_scale, w1, w1_scale, w2, w2_scale, sorted_token_ids,
                                                 expert_ids, num_tokens_post_padded, topk_weights, hidden_states,
                                                 topk, block_m, bn, wn, stages, routed_scaling_factor)
```

## Weight interleaving

Alpha-MoE requires weights of Up projection and Gate to be interleaved in chunks of 8 and scales to be interleaved in chunks of 1. We provide a helper function for it:

```py
from alpha_moe_python.utils import interleave_tensor
w1 = interleave_tensor(w1, rep=8)
w1_scale = interleave_tensor(w1_scale, rep=1)
```

## Usage inside SGLang

For sglang we provide a patch file inside extra. After pulling the official SGLang docker container and installing Alpha-MoE you can 
```
git apply AlphaMoe/extra/sglang.patch
```

And run the MoE model with 

```
ALPHA_MOE_CONFIG=moe_jit.json python -m sglang.launch_server ...
```

## Usage inside vLLM

Alpha-MoE plugs into vLLM as a general-plugin that overrides
`CompressedTensorsW4A8Fp8MoEMethod` for the `int4×fp8` scheme. This works
around vLLM cutlass W4A8's `intermediate_size_per_partition % 256 == 0`
assertion, enabling models where per-partition I is 128 (e.g.
Qwen3.5-MoE at TP=8, I=1024/8=128).

One-shot install (auto-discovers venv, builds `.so` to
`$ALPHA_MOE_BUILD_DIR` — default `~/.cache/alpha-moe/<abi-tag>/`,
generates the vLLM plugin shim under `$BUILD_DIR/_plugin_pkg/` and
pip-installs it editable into the venv, then prints the env vars to
export):

```
bash install_alpha_moe_for_vllm.sh
```

Set `ALPHA_MOE_BUILD_DIR=/path/to/dir` before running to relocate the
build tree (both the install script and any launcher that later loads
the plugin must agree on this path).

If you suspect a layout / dequant bug in the integration, dump a layer's
kernel-format weights from vLLM at load time and cross-check against the
pure-PyTorch reference with `test/verify_dump_vs_reference.py` (see the
script's docstring for the full workflow).

# W4A8 variant

In addition to the W8A8 kernel, Alpha-MoE provides a **W4A8** variant where both the Up and Down projection weights are stored as INT4 (packed 2 nibbles per `uint8`) and dequantized to FP8 on the fly inside the kernel, while activations stay in FP8. The torch binding and its interface live alongside the W8A8 one in `alpha_moe_ops.py`:

```Py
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
    Args:
        x: Input tensor [M, K] in FP8 format
        x_scale: Per-token scale of x, shape [M], fp32 (single scalar per row)
        w: First weight matrix [num_experts, N, K/2] in uint8 (INT4 packed, up projection)
        w_scale: Per-row, K-group-128 scale for w, shape [E, N, K/128], fp32 (matches cutlass / v17_w4a8_rtn layout)
        w2: Second weight matrix [num_experts, K, (N//2)//2] in uint8 (INT4 packed, down projection)
        w2_scale: Per-row, K-group-128 scale for w2, shape [E, K, (N/2)/128], fp32
        ... (remaining args identical to fused_moe_w8a8_up_down)
        out: Pre-allocated output tensor [M, K] in BF16 format (must be zero-initialized)
    """
```

The differences from `fused_moe_w8a8_up_down` are:
- Weights are `uint8` INT4-packed (last dim halved)
- Weight scales are **per-row, K-group-128** (`[E, N, K/128]`), not block-128×128
- Activation scale is **per-token** (`[M]`), not per-token-group-128
- `out` must still be zero-initialized as usual

## W4A8 file overview

The W4A8 implementation and its tooling are organized as follows:

| File | Description |
|------|-------------|
| `csrc/kernels/common/moe_common.cuh` | Shared device-side helpers (error macros, `fp8` alias, swizzle/descriptor, `wgmma`/`ldmatrix`, barriers) used by both the W8A8 and W4A8 kernels. |
| `csrc/kernels/fused_moe_w4a8/fused_moe_w4a8_up_down_acc.cu` | The W4A8 fused MoE kernel: INT4→FP8 dequant (`lop3`+`prmt` LUT), W4A8 SMEM layouts, the WGMMA up/down kernel, and the launch/dispatch wrappers. Uses per-row weight scales + per-token activation scales (matches cutlass / v17_w4a8_rtn ckpt layout). |
| `jit_moe_vllm_w4a8.py` | JIT config tuner for the per-row W4A8 kernel. Sweeps `(block_m, block_n, warp_n, stages)` per batch size and writes `configs/moe_jit_{E}_{N}_{K}_w4a8.json`. |
| `test/test_moe_correctness_w4a8.py` | Correctness test for the W4A8 kernel vs a pure-PyTorch fp32 reference (with simulated fp8 quantization). Sweeps several shapes × tile configs. |
| `test/test_moe_performance_w4a8.py` | Performance test for the W4A8 kernel using the best tile per batch size from `configs/moe_jit_{E}_{N}_{K}_w4a8.json`. |
| `configs/moe_jit_{E}_{N}_{K}_w4a8.json` | Tuned configs produced by `jit_moe_vllm_w4a8.py` and consumed by `get_best_config`. |

The INT4 packing helpers used by the tests and tuner are shared from `alpha_moe_python/utils.py`:

```py
from alpha_moe_python.utils import pack_int4, unpack_int4, interleave_tensor
```

## Finding optimal configurations (W4A8)

Just like the W8A8 path, the W4A8 kernel exposes `block_m`, `block_n`, `warp_n` and `stages` tuning parameters. Use `jit_moe_vllm_w4a8.py` with the shapes your model uses (run from the project root). Example for v17_w4a8_rtn at TP=8 (E=512, N=2*I=256, K=4096):

```
python jit_moe_vllm_w4a8.py --E 512 --N 256 --K 4096 --no-shared-expert \
    --batch-sizes 1 16 64 128 256 512 1024 \
    --out-config configs/moe_jit_512_256_4096_w4a8.json
```

This writes the best configuration per batch size to `configs/moe_jit_{E}_{N}_{K}_w4a8.json` (the default output path is derived from `E/N/K`). Pre-tuned configs for v17_w4a8_rtn are shipped in `configs/`:
- `moe_jit_512_256_4096_w4a8.json` — TP=8 (I=128)
- `moe_jit_512_512_4096_w4a8.json` — TP=4 (I=256)

As with W8A8, `get_best_config` picks the best entry for the current number of input tokens at inference time:

```py
M = num_tokens
local_conf = get_best_config(os.getenv("ALPHA_MOE_CONFIG_W4A8"), M)
block_m = local_conf["block_m"]
bn = local_conf["block_n"]
wn = local_conf["warp_n"]
stages = local_conf["stages"]

# Per-token fp8 quant of activations:
x_fp = hidden_states.float()
A_scale = (x_fp.abs().amax(dim=-1).clamp(min=1e-12) / 448.0).to(torch.float32)
A = (x_fp / A_scale.unsqueeze(-1)).to(torch.float8_e4m3fn)
hidden_states.zero_()

torch.ops.alpha_moe.fused_moe_w4a8_up_down(A, A_scale, w1, w1_scale, w2, w2_scale, sorted_token_ids,
                                                 expert_ids, num_tokens_post_padded, topk_weights, hidden_states,
                                                 topk, block_m, bn, wn, stages, routed_scaling_factor)
```

Here `w1` and `w2` are the INT4-packed (`uint8`) weights prepared as described below.

## Weight interleaving (W4A8)

W4A8 has the same SwiGLU interleaving requirement as W8A8 (Up projection and Gate interleaved in chunks of 8), but the weights must additionally be **INT4-packed**, and the scales are **per-row + per-128-K-group** (not block-128×128):

```py
from alpha_moe_python.utils import pack_int4, interleave_tensor

# Up projection (gate+up): pack INT4, then interleave in chunks of 8 on N
w1 = interleave_tensor(pack_int4(w1_int8), rep=8)        # [E, 2*I, K/2] uint8
w1_scale = interleave_tensor(w1_scale_per_row, rep=8)    # [E, 2*I, K/128] fp32

# Down projection: pack INT4 only (no interleaving)
w2 = pack_int4(w2_int8)                                  # [E, K, I/2] uint8
w2_scale = w2_scale_per_row                              # [E, K, I/128] fp32
```

`pack_int4` expects an `int8` tensor with values in `[-8, 7]` and an even last dimension; it returns a `uint8` tensor with the last dimension halved (`unpack_int4` is provided as the inverse).
