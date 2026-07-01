"""vLLM integration for alpha-moe W4A8 kernel.

This module provides a drop-in replacement for vLLM's
``CompressedTensorsW4A8Fp8MoEMethod`` (cutlass-based) that uses the alpha-moe
WGMMA W4A8 kernel instead, sidestepping cutlass's ``K % 256 == 0 AND
intermediate_size % 256 == 0`` hard constraint (which blocks e.g. Qwen3.5
when ``intermediate_size_per_partition == 128``).

The alpha-moe kernel still requires:

  * ``hidden_size % 256 == 0``   (DOWN tile BN2 = 256 along output K)
  * ``intermediate_size_per_partition * 2 % (BN * WN) == 0``  (UP tile)
  * ``BN * WN / 2 == 128``       (BK2 must equal one K2 group of 128 cols)

so it is NOT a universal solution; it specifically unblocks the
``hidden % 256 == 0`` but ``2*intermediate % 256 != 0`` corner that cutlass
rejects.

Usage::

    # In your vLLM server entrypoint, BEFORE constructing the engine:
    from alpha_moe_python.vllm_integration import register_alpha_moe_w4a8
    register_alpha_moe_w4a8()

This monkey-patches
``CompressedTensorsMoEMethod.get_moe_method`` so that the W4A8 FP8 branch
returns ``AlphaMoeW4A8Method`` instead of the cutlass-backed one. vLLM
itself is unchanged.
"""

from __future__ import annotations

import logging
from typing import Any

import torch

import alpha_moe  # noqa: F401  (registers torch.ops.alpha_moe.*)
from alpha_moe_python.utils import interleave_tensor, get_best_config

logger = logging.getLogger(__name__)


# Env var pointing at a tuned tile config produced by jit_moe_vllm_w4a8.py
# (matches the README convention). When set, AlphaMoeW4A8Method.apply() will
# pick the best (block_m, block_n, warp_n, stages) per current num-tokens M.
# When unset, the class-level defaults are used (slow but always correct).
_ALPHA_MOE_CONFIG_ENV = "ALPHA_MOE_CONFIG_W4A8"

# Module-level one-shot flag: only dump the FIRST layer that enters
# process_weights_after_loading. Avoids needing to know exact layer_name.
_ALPHA_MOE_DUMP_DONE = False


# -----------------------------------------------------------------------------
# The alpha-moe-backed W4A8 MoE method.
# -----------------------------------------------------------------------------
def _build_alpha_moe_w4a8_method_cls():
    """Lazily import vLLM symbols and build the subclass.

    Doing this inside a function avoids importing vLLM at module import time,
    which lets users import this module from non-vLLM contexts (e.g. the
    correctness harness) without dragging in vLLM.
    """
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe.compressed_tensors_moe_w4a8_fp8 import (  # noqa E501
        CompressedTensorsW4A8Fp8MoEMethod,
    )
    from vllm.model_executor.layers.quantization.utils.quant_utils import (
        convert_packed_uint4b8_to_signed_int4_inplace,
    )
    from vllm.model_executor.utils import replace_parameter
    from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
        moe_align_block_size,
    )
    from vllm.model_executor.layers.fused_moe.config import (
        FusedMoEQuantConfig,
    )
    from vllm.model_executor.layers.fused_moe import (
        FusedMoeWeightScaleSupported,
    )
    from vllm.model_executor.utils import set_weight_attrs

    class AlphaMoeW4A8Method(CompressedTensorsW4A8Fp8MoEMethod):
        """Drop-in W4A8 MoE method backed by alpha-moe's WGMMA kernel.

        Reuses parent's ``create_weights`` (so vLLM's standard parameter names
        and weight-loader semantics are preserved), but completely overrides
        ``process_weights_after_loading`` and ``apply`` to use the alpha-moe
        kernel layout and op.
        """

        # ---- tuning knobs ----
        # These match the harness defaults that have been verified correct.
        # Real-world tuning should be done per-shape via alpha-moe's tuner.
        block_m: int = 16
        block_n: int = 64
        warp_n: int = 4
        stages: int = 3
        scaling_factor: float = 1.0

        def create_weights(
            self,
            layer: torch.nn.Module,
            num_experts: int,
            hidden_size: int,
            intermediate_size_per_partition: int,
            params_dtype: torch.dtype,
            **extra_weight_attrs,
        ) -> None:
            """Override parent's create_weights to drop the cutlass-only
            ``intermediate_size_per_partition % 256 == 0`` assertion.

            alpha-moe only needs ``hidden_size % 256 == 0`` (DOWN tile BN2).
            Everything else (parameter shapes, dtypes, scale layout, weight
            loader attrs) is identical to the parent class so that vLLM's
            standard checkpoint loader can populate the params unchanged.
            """
            layer.num_experts = num_experts
            layer.orig_dtype = params_dtype
            layer.weight_block_size = None

            # alpha-moe DOWN-tile requirement (still strict, unrelated to TP).
            assert hidden_size % 256 == 0, (
                f"alpha-moe W4A8 requires hidden_size % 256 == 0, got "
                f"{hidden_size}"
            )
            # NOTE: parent class additionally asserts
            #   intermediate_size_per_partition % 256 == 0
            # which is a cutlass-grouped-gemm requirement. alpha-moe's WGMMA
            # tiling does not need it, so we intentionally drop it.

            # storage type, pack 8xint4 into int32 (matches parent loader)
            params_dtype = torch.int32

            # WEIGHTS
            w13_weight_packed = torch.nn.Parameter(
                torch.empty(
                    num_experts,
                    2 * intermediate_size_per_partition,
                    hidden_size // self.packed_factor,
                    dtype=params_dtype,
                ),
                requires_grad=False,
            )
            layer.register_parameter("w13_weight_packed", w13_weight_packed)
            set_weight_attrs(w13_weight_packed, extra_weight_attrs)

            w2_weight_packed = torch.nn.Parameter(
                torch.empty(
                    num_experts,
                    hidden_size,
                    intermediate_size_per_partition // self.packed_factor,
                    dtype=params_dtype,
                ),
                requires_grad=False,
            )
            layer.register_parameter("w2_weight_packed", w2_weight_packed)
            set_weight_attrs(w2_weight_packed, extra_weight_attrs)

            # SCALES (loaded as bf16, converted in process_weights_after_loading)
            w13_weight_scale = torch.nn.Parameter(
                torch.ones(
                    num_experts,
                    2 * intermediate_size_per_partition,
                    hidden_size // self.group_size,
                    dtype=layer.orig_dtype,
                ),
                requires_grad=False,
            )
            layer.register_parameter("w13_weight_scale", w13_weight_scale)

            w2_weight_scale = torch.nn.Parameter(
                torch.ones(
                    num_experts,
                    hidden_size,
                    intermediate_size_per_partition // self.group_size,
                    dtype=layer.orig_dtype,
                ),
                requires_grad=False,
            )
            layer.register_parameter("w2_weight_scale", w2_weight_scale)
            extra_weight_attrs.update(
                {"quant_method": FusedMoeWeightScaleSupported.GROUP.value}
            )
            set_weight_attrs(w13_weight_scale, extra_weight_attrs)
            set_weight_attrs(w2_weight_scale, extra_weight_attrs)

            # weight shapes
            w2_weight_shape = torch.nn.Parameter(
                torch.empty(num_experts, 2), requires_grad=False
            )
            layer.register_parameter("w2_weight_shape", w2_weight_shape)
            set_weight_attrs(w2_weight_shape, extra_weight_attrs)
            w13_weight_shape = torch.nn.Parameter(
                torch.empty(num_experts, 2), requires_grad=False
            )
            layer.register_parameter("w13_weight_shape", w13_weight_shape)
            set_weight_attrs(w13_weight_shape, extra_weight_attrs)

            # don't use input scales (per-token dynamic at apply() time)
            layer.w13_input_scale = None
            layer.w2_input_scale = None

        def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
            # 1) cutlass uint4b8 encoding -> signed int4 (same 4-bit values
            #    alpha-moe expects, still packed in int32 here).
            convert_packed_uint4b8_to_signed_int4_inplace(layer.w13_weight_packed)
            convert_packed_uint4b8_to_signed_int4_inplace(layer.w2_weight_packed)
            # mirror the sync in the cutlass path; required for tp>1
            # (see CutlassW4A8LinearKernel comments).
            torch.accelerator.synchronize()

            # 2) reinterpret int32 -> uint8.
            #    int32 [E, N, K/8] = bytewise [E, N, K/2] uint8 in alpha-moe's
            #    "low nibble = even K, high nibble = odd K" layout (verified
            #    by reading vllm convert_packed_uint4b8_to_signed_int4_inplace
            #    nibble order vs alpha-moe pack_int4).
            w13_u8 = layer.w13_weight_packed.view(torch.uint8).contiguous()
            w2_u8 = layer.w2_weight_packed.view(torch.uint8).contiguous()
            # shapes:
            #   w13_u8: [E, 2*I, hidden/2]    (N = 2*I axis)
            #   w2_u8:  [E, hidden, I/2]
            assert w13_u8.dim() == 3 and w2_u8.dim() == 3, (
                f"unexpected weight rank w13={w13_u8.shape} w2={w2_u8.shape}"
            )

            # 3) SwiGLU rep=8 interleave on w13's N axis (both weight and scale).
            #    vLLM ckpt stores gate || up concatenated along N. alpha-moe's
            #    kernel expects every 8 gate rows followed by 8 up rows on N.
            w13_interleaved = interleave_tensor(w13_u8, rep=8)
            w13_scale_f32 = layer.w13_weight_scale.float().contiguous()
            w13_scale_interleaved = interleave_tensor(w13_scale_f32, rep=8)

            # 4) w2 needs no interleave; just promote scale to fp32.
            w2_scale_f32 = layer.w2_weight_scale.float().contiguous()

            # 5) Sanity: alpha-moe kernel requires hidden_size (= K in UP /
            #    N2 in DOWN) divisible by 256 because DOWN tile BN2 = 256.
            E, N_full, K_half = w13_interleaved.shape
            hidden_size = K_half * 2
            assert hidden_size % 256 == 0, (
                f"alpha-moe W4A8 requires hidden_size % 256 == 0, got {hidden_size}"
            )

            # 6) Replace parameters.
            replace_parameter(
                layer, "w13_weight_packed",
                torch.nn.Parameter(w13_interleaved, requires_grad=False),
            )
            replace_parameter(
                layer, "w2_weight_packed",
                torch.nn.Parameter(w2_u8, requires_grad=False),
            )
            replace_parameter(
                layer, "w13_weight_scale",
                torch.nn.Parameter(w13_scale_interleaved, requires_grad=False),
            )
            replace_parameter(
                layer, "w2_weight_scale",
                torch.nn.Parameter(w2_scale_f32, requires_grad=False),
            )

            # Channel-scale / per-tensor input scale machinery from the parent
            # cutlass class is unused here.
            layer.w13_weight_chan_scale = None
            layer.w2_weight_chan_scale = None

            # ---- one-shot DEBUG DUMP: save 1 layer + 1 expert worth of
            # converted weights/scales so we can offline-verify the layout
            # against alpha-moe test_moe_correctness_w4a8.py reference.
            # Triggered by ALPHA_MOE_DEBUG_DUMP=<path>. Only rank0 + only
            # the first matching layer name dumps.
            import os
            _dump_path = os.environ.get("ALPHA_MOE_DEBUG_DUMP", "")
            _dump_layer_match = os.environ.get(
                "ALPHA_MOE_DEBUG_LAYER",
                "language_model.model.layers.0.mlp.experts",
            )
            _real_layer_name = getattr(self, "layer_name", "<missing>")
            # Unconditional probe so we can see the real layer_name even if
            # the match below fails.
            print(
                f"[alpha-moe][DEBUG] process_weights_after_loading entered: "
                f"self.layer_name={_real_layer_name!r} "
                f"dump_path={_dump_path!r} "
                f"match={_dump_layer_match!r}",
                flush=True,
            )
            # Use module-level one-shot flag so we always dump the FIRST layer
            # that enters here, regardless of name (avoids any layer_name
            # mismatch). The match env still works if explicitly set and
            # differs from the default.
            global _ALPHA_MOE_DUMP_DONE
            _should_dump = bool(_dump_path) and not _ALPHA_MOE_DUMP_DONE
            if _should_dump:
                _ALPHA_MOE_DUMP_DONE = True
                _dump_layer_match = _real_layer_name
            if _should_dump:
                # Only rank0 (avoid 8x writes).
                try:
                    from vllm.distributed import get_tensor_model_parallel_rank
                    rank = get_tensor_model_parallel_rank()
                except Exception:
                    rank = 0
                if rank == 0:
                    import torch as _torch
                    blob = {
                        "layer_name": _dump_layer_match,
                        "w13_packed_u8_interleaved": w13_interleaved.detach().cpu(),
                        "w13_scale_f32_interleaved": w13_scale_interleaved.detach().cpu(),
                        "w2_packed_u8": w2_u8.detach().cpu(),
                        "w2_scale_f32": w2_scale_f32.detach().cpu(),
                        "global_num_experts": int(layer.global_num_experts),
                        "hidden_size": int(hidden_size),
                        "intermediate_size_per_partition": int(N_full // 2),
                    }
                    _torch.save(blob, _dump_path)
                    print(
                        f"[alpha-moe][DEBUG] dumped layer={_dump_layer_match} "
                        f"to {_dump_path}: "
                        f"w13={tuple(w13_interleaved.shape)} "
                        f"w13_scale={tuple(w13_scale_interleaved.shape)} "
                        f"w2={tuple(w2_u8.shape)} "
                        f"w2_scale={tuple(w2_scale_f32.shape)}",
                        flush=True,
                    )
                    if os.environ.get("ALPHA_MOE_DEBUG_DUMP_EXIT", "0") == "1":
                        print(
                            "[alpha-moe][DEBUG] ALPHA_MOE_DEBUG_DUMP_EXIT=1, "
                            "forcing process exit to avoid full init.",
                            flush=True,
                        )
                        os._exit(0)

        # The parent class's apply() goes through cutlass_moe_w4a8_fp8. We
        # need a completely separate code path that calls the alpha-moe op.
        def apply(
            self,
            layer: "Any",
            x: torch.Tensor,
            topk_weights: torch.Tensor,
            topk_ids: torch.Tensor,
            shared_experts_input: torch.Tensor | None,
        ) -> torch.Tensor:
            if getattr(layer, "enable_eplb", False):
                raise NotImplementedError(
                    "EPLB not supported for AlphaMoeW4A8Method yet."
                )

            assert x.dtype in (torch.bfloat16, torch.float16), (
                f"alpha-moe W4A8 expects bf16/fp16 input, got {x.dtype}"
            )
            M, K = x.shape
            E = layer.global_num_experts
            top_k = topk_ids.shape[1]

            # ---- pick tile config: tuned-from-JSON if env points to one,
            # otherwise the conservative class-level defaults.
            import os
            cfg_path = os.environ.get(_ALPHA_MOE_CONFIG_ENV) or ""
            if cfg_path:
                conf = get_best_config(cfg_path, M)
                block_m = int(conf["block_m"])
                block_n = int(conf["block_n"])
                warp_n = int(conf["warp_n"])
                stages = int(conf["stages"])
            else:
                block_m = self.block_m
                block_n = self.block_n
                warp_n = self.warp_n
                stages = self.stages

            # 1) per-token fp8 quantization of x.
            x_fp = x.float()
            amax = x_fp.abs().amax(dim=-1).clamp(min=1e-12)
            x_scale = (amax / 448.0).to(torch.float32)
            x_fp8 = (x_fp / x_scale.unsqueeze(-1)).to(torch.float8_e4m3fn)

            # 2) align tokens to blocks per expert (block size must equal kernel BM).
            sorted_token_ids, expert_ids, num_tokens_post_padded = moe_align_block_size(
                topk_ids, block_m, E
            )

            # 3) allocate zero output (kernel writes in-place via cp.reduce.async).
            out = torch.zeros((M, K), dtype=x.dtype, device=x.device)

            # 4) call alpha-moe.
            torch.ops.alpha_moe.fused_moe_w4a8_up_down(
                x_fp8,
                x_scale,
                layer.w13_weight_packed,
                layer.w13_weight_scale,
                layer.w2_weight_packed,
                layer.w2_weight_scale,
                sorted_token_ids,
                expert_ids,
                num_tokens_post_padded,
                topk_weights.to(torch.float32),
                out,
                top_k,
                block_m,
                block_n,
                warp_n,
                stages,
                self.scaling_factor,
            )

            if shared_experts_input is not None:
                # NOTE: `shared_experts_input` is the INPUT given to the
                # shared-experts MLP (a copy of hidden_states), NOT the
                # shared-experts output. The runner (moe_runner.py:647)
                # already does `result = shared_output + fused_output` outside
                # of `apply()`. Adding it here would inject raw hidden_states
                # into the routed output and produce garbage. Just ignore.
                pass
            return out

        # We don't use the parent's modular-kernel/cutlass machinery, so
        # neutralize it.
        def select_gemm_impl(self, prepare_finalize, layer):  # noqa: D401
            raise NotImplementedError(
                "AlphaMoeW4A8Method does not use vLLM's modular GEMM path; "
                "it calls torch.ops.alpha_moe directly from apply()."
            )

        def get_fused_moe_quant_config(self, layer):  # noqa: D401
            # Returning None tells vLLM "no modular-kernel quant config"; the
            # parent base will fall back to monolithic apply().
            return None

        @property
        def supports_internal_mk(self) -> bool:
            return False

    return AlphaMoeW4A8Method


# -----------------------------------------------------------------------------
# Monkey-patch entry point.
# -----------------------------------------------------------------------------
_PATCHED = False


def register_alpha_moe_w4a8() -> None:
    """Redirect vLLM's W4A8 FP8 MoE branch to the alpha-moe kernel.

    Idempotent. Safe to call multiple times.
    """
    global _PATCHED
    if _PATCHED:
        return

    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors_moe.compressed_tensors_moe import (  # noqa E501
        CompressedTensorsMoEMethod,
    )

    AlphaMoeW4A8Method = _build_alpha_moe_w4a8_method_cls()
    # NOTE: In Py3.10+ accessing a @staticmethod through the class returns
    # a plain function (no __func__ wrapper). Grab it directly.
    original_get_moe_method = CompressedTensorsMoEMethod.get_moe_method

    def patched_get_moe_method(quant_config, layer, layer_name):  # noqa: D401
        # Probe whether this layer would have hit the W4A8 FP8 branch.
        scheme_dict = quant_config.get_scheme_dict(
            layer, layer_name + ".0.gate_proj"
        )
        if scheme_dict is not None:
            weight_quant = scheme_dict.get("weights")
            input_quant = scheme_dict.get("input_activations")
            if quant_config._is_fp8_w4a8_sm90(weight_quant, input_quant):
                # NOTE: use print() instead of logger.info() so the line is
                # never swallowed by vLLM's per-module log-level filters. We
                # rely on this to confirm the monkey-patch chain is alive.
                print(
                    f"[alpha-moe] redirecting "
                    f"CompressedTensorsW4A8Fp8MoEMethod -> AlphaMoeW4A8Method "
                    f"for layer {layer_name}",
                    flush=True,
                )
                logger.info(
                    "[alpha-moe] redirecting CompressedTensorsW4A8Fp8MoEMethod "
                    "-> AlphaMoeW4A8Method for layer %s", layer_name,
                )
                return AlphaMoeW4A8Method(
                    weight_quant, input_quant, layer.moe_config
                )
        return original_get_moe_method(quant_config, layer, layer_name)

    CompressedTensorsMoEMethod.get_moe_method = staticmethod(patched_get_moe_method)
    _PATCHED = True
    print(
        "[alpha-moe] register_alpha_moe_w4a8: monkey-patch installed on "
        "CompressedTensorsMoEMethod.get_moe_method",
        flush=True,
    )
    logger.info("[alpha-moe] register_alpha_moe_w4a8: patch installed")


__all__ = ["register_alpha_moe_w4a8"]
