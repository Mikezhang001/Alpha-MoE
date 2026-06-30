"""
jit_moe.py adapted for vLLM (replaces SGLang imports).
Usage for Qwen3.5-397B-A17B-FP8 with TP=8:
    python jit_moe_vllm.py --E 512 --N 256 --K 4096 --top-k 10 --shared-expert \
        --out-config moe_jit_513_256_4096.json
"""

import os
import sys

sys.path.insert(0, "/root/workspace/vllm")

import torch
import json
import argparse
from statistics import mean

import alpha_moe
from alpha_moe_python.utils import get_best_config

from vllm.model_executor.layers.quantization.utils.fp8_utils import (
    per_token_group_quant_fp8,
)
from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
    moe_align_block_size,
)


def bench_kineto(fn, kernel_name: str = "moe", num_tests: int = 25):
    # warmup
    for _ in range(5):
        fn()
    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(num_tests):
        fn()
    end.record()
    torch.cuda.synchronize()
    # return average time in microseconds
    return start.elapsed_time(end) / num_tests * 1000


def generate_topk_ids(num_experts, num_tokens, top_k, balancedness=1.0):
    uniform = torch.ones(num_experts) / num_experts
    skewed = torch.zeros(num_experts)
    skewed[0] = 1.0
    probs = balancedness * uniform + (1 - balancedness) * skewed
    topk_ids = torch.multinomial(probs, num_tokens * top_k, replacement=True)
    topk_ids = topk_ids.view(num_tokens, top_k)
    return topk_ids


def parse_arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--batch-sizes",
        type=int,
        nargs="+",
        default=[1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192],
    )
    parser.add_argument(
        "--balancedness", type=float, nargs="+", default=[0.8, 0.7, 0.6, 0.5]
    )
    parser.add_argument("--N", type=int, default=256)
    parser.add_argument("--K", type=int, default=4096)
    parser.add_argument("--E", type=int, default=512, help="num routed experts (excl. shared)")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument(
        "--shared-expert",
        default=False,
        action=argparse.BooleanOptionalAction,
    )
    parser.add_argument("--out-config", default=None)
    parser.add_argument(
        "--scaling-factor", type=float, default=1.0, help="routed_scaling_factor"
    )
    return parser.parse_args()


torch.manual_seed(42)
torch.set_default_device("cuda:0")

if __name__ == "__main__":
    args = parse_arguments()

    hidden_size = args.K
    top_k = args.top_k + int(args.shared_expert)
    block_shape = [128, 128]
    E = args.E + int(args.shared_expert)
    N = args.N
    K = args.K

    print(f"Config: E={E} N={N} K={K} top_k={top_k} shared_expert={args.shared_expert}")
    print(f"  w1: [{E}, {N}, {K}]  w2: [{E}, {K}, {N//2}]")

    w1 = torch.randn((E, N, K)).to(torch.float8_e4m3fn).to("cuda:0")
    w2 = torch.randn((E, K, N // 2)).to(torch.float8_e4m3fn).to("cuda:0")

    w1_scale = (
        torch.randn(
            (E, w1.shape[1] // block_shape[0], w1.shape[2] // block_shape[1]),
            dtype=torch.float32,
        )
        * 0.01
    ).to("cuda:0")
    w2_scale = (
        torch.randn(
            (E, w2.shape[1] // block_shape[0], w2.shape[2] // block_shape[1]),
            dtype=torch.float32,
        )
        * 0.01
    ).to("cuda:0")

    batch_sizes = args.batch_sizes
    balancedness_values = args.balancedness
    out_config = args.out_config or f"moe_jit_{E}_{N}_{K}.json"
    conf_to_save = {}

    for num_tokens in batch_sizes:
        entries = {}
        for block_m in range(8, 129, 8):
            for bn, wn in [(64, 4), (32, 8)]:
                for stages in range(1, 6):
                    entries[(block_m, bn, wn, stages)] = []
        print(f"Batch size {num_tokens}")

        topk_weights = torch.nn.functional.softmax(
            torch.randn((num_tokens, top_k), dtype=torch.float32), dim=-1
        ).to("cuda:0")

        all_topks = []
        for balancedness in balancedness_values:
            topk_ids = generate_topk_ids(E - int(args.shared_expert), num_tokens, top_k - int(args.shared_expert))
            if args.shared_expert:
                topk_ids = torch.hstack(
                    (
                        topk_ids,
                        torch.ones(num_tokens).view(num_tokens, 1).to(torch.int32) * (E - 1),
                    )
                )
            all_topks.append(topk_ids.to("cuda:0"))

        for topk_ids in all_topks:
            x = torch.empty((num_tokens, hidden_size), dtype=torch.bfloat16, device="cuda:0").normal_(mean=0, std=0.05)
            x_q, x_scale = per_token_group_quant_fp8(x, block_shape[1])

            for block_m in range(8, 129, 8):
                for bn, wn in [(64, 4), (32, 8)]:
                    for stages in range(1, 6):
                        if num_tokens < block_m and block_m != 16:
                            continue
                        if stages == 5 and block_m > 100:
                            continue

                        sorted_token_ids, expert_ids, num_tokens_post_padded = (
                            moe_align_block_size(topk_ids, block_m, E)
                        )
                        out = torch.zeros_like(x)

                        try:
                            torch.ops.alpha_moe.fused_moe_w8a8_up_down(
                                x_q, x_scale, w1, w1_scale, w2, w2_scale,
                                sorted_token_ids, expert_ids, num_tokens_post_padded,
                                topk_weights, out, top_k,
                                block_m, bn, wn, stages, args.scaling_factor,
                            )
                            new_time = bench_kineto(
                                lambda: torch.ops.alpha_moe.fused_moe_w8a8_up_down(
                                    x_q, x_scale, w1, w1_scale, w2, w2_scale,
                                    sorted_token_ids, expert_ids, num_tokens_post_padded,
                                    topk_weights, out, top_k,
                                    block_m, bn, wn, stages, args.scaling_factor,
                                )
                            )
                            entries[(block_m, bn, wn, stages)].append(new_time)
                        except Exception:
                            pass

        # Pick best config for this batch size and write immediately
        t = [(k, mean(v)) for k, v in entries.items() if len(v) > 0]
        if not t:
            continue
        (block_m, bn, wn, stages), best_time = sorted(t, key=lambda x: x[1])[0]
        conf_to_save[num_tokens] = {
            "block_m": block_m,
            "block_n": bn,
            "warp_n": wn,
            "stages": stages,
        }
        with open(out_config, "w") as f:
            json.dump(conf_to_save, f, indent=2)
        print(f"  -> best: block_m={block_m} block_n={bn} warp_n={wn} stages={stages} ({best_time:.1f}us) | saved")

    print(f"Done. Final config: {out_config}")
