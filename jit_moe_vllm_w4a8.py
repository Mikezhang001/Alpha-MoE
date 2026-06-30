"""
JIT config tuning for Alpha-MoE w4a8 kernel — per-row weight scale + per-token
activation scale paradigm (the new layout used by AlphaMoeW4A8Method that
matches v17_w4a8_rtn / cutlass ckpts).

Layout summary:
  - w1_scale shape: [E, N, K/128] (per output row)
  - w2_scale shape: [E, K, (N/2)/128] (per output row)
  - x is quantized per-token (single fp32 scale per row), not per-group-128.
  - interleave_tensor(..., rep=8) applied to w1 and w1_scale on the N axis for
    the SwiGLU layout — same as the production adapter.

Each (batch_size, bm, bn, wn, stages) combination runs in its own subprocess
with full CUDA context isolation; configs are saved per-batch incrementally
so the run is resumable.

==============================================================================
DEPENDENCIES
==============================================================================
  - torch (cuda)
  - alpha_moe (this repo's compiled extension; run `python setup.py build_ext
    --inplace` first)
  - vllm (for `moe_align_block_size`); resolved in this order:
      1. $ALPHA_MOE_VLLM_PATH env var (caller-provided source root)
      2. already importable from venv site-packages
      3. fallback: /root/workspace/vllm  (this repo's dev convention)
    Failure at any of the three steps -> the script aborts with a clear
    instruction message at startup (sanity-checked in main, re-checked inside
    each worker subprocess).

Usage:
    # v17 TP=8 target shape:
    python jit_moe_vllm_w4a8.py --E 512 --N 256 --K 4096 --no-shared-expert \\
        --batch-sizes 1 16 64 128 256 512 1024 \\
        --out-config configs/moe_jit_512_256_4096_w4a8.json

    # If vllm is at a non-standard location:
    ALPHA_MOE_VLLM_PATH=/path/to/vllm python jit_moe_vllm_w4a8.py ...
"""

import json
import argparse
import subprocess
import sys
import os
import tempfile
import time


def parse_arguments():
    parser = argparse.ArgumentParser(description="w4a8 per-row JIT Config Tuning")

    parser.add_argument(
        "--batch-sizes",
        type=int,
        nargs="+",
        default=None,
        help="Batch sizes to benchmark (default: 7 key points; use --full for all)",
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help="Full tuning: 16 to 1024 step 4 (252 points).",
    )
    parser.add_argument(
        "--balancedness",
        type=float,
        nargs="+",
        default=[0.7, 0.5],
        help="Balancedness values to test",
    )
    parser.add_argument("--N", type=int, default=256,
                        help="N = 2 * intermediate_size_per_partition")
    parser.add_argument("--K", type=int, default=2048,
                        help="K = hidden_size")
    parser.add_argument("--E", type=int, default=256,
                        help="num experts (will be +1 if --shared-expert)")
    parser.add_argument("--top-k", type=int, default=8)
    parser.add_argument(
        "--shared-expert", default=False, action=argparse.BooleanOptionalAction,
        help="Add one shared expert (default: off; Qwen3.5 has no shared expert)",
    )
    parser.add_argument(
        "--out-config",
        default=None,
        help="Where to store config, default: configs/moe_jit_E_N_K_w4a8.json",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=300,
        help="Lower bound for per-batch subprocess timeout in seconds. "
             "Actual budget = max(timeout, 30 + n_configs * 3).",
    )
    parser.add_argument(
        "--warmup-iters",
        type=int,
        default=3,
        help="Number of warmup iterations",
    )
    parser.add_argument(
        "--bench-iters",
        type=int,
        default=10,
        help="Number of benchmark iterations",
    )
    parser.add_argument(
        "--force",
        default=False,
        action="store_true",
        help="Re-tune even batch sizes that already have a saved best config. "
             "Default behavior is incremental: skip already-tuned batches so "
             "you can extend --batch-sizes without redoing prior work.",
    )
    parser.add_argument(
        "--scaling-factor", type=float, default=2.5,
        help="Final scaling factor passed to the kernel (matches harness).",
    )

    return parser.parse_args()


# ============================================================================
# Worker script template — run in subprocess per BATCH SIZE (sweeps all configs).
# ============================================================================
# Optimization vs the original 1-config-per-subprocess design:
#   * One subprocess builds weights / routing / quantized x once
#   * Then loops over all (bm, bn, wn, stages) configs in that subprocess
#   * Each config gets its own warmup + timed loop
#   * A single bad config that crashes / hangs still wastes only one subprocess
#     (the outer driver has a wall-clock timeout per batch size)
# This eliminates ~25s/config of Python + torch + vllm import + cuda init
# overhead, cutting the typical 7.5min/batch tune time to <1min/batch.
#
# The worker mirrors what AlphaMoeW4A8Method.apply() does so the tuning numbers
# reflect the real production code path:
#   * per-token fp8 quant of x:  x_scale = amax/448 ; x_fp8 = (x/scale).to(fp8)
#   * weights in per-row scale layout
#   * interleave_tensor(rep=8) on w1 weight and w1 scale
#   * moe_align_block_size using vLLM's implementation
#
WORKER_SCRIPT = r"""
import sys, os

# vLLM dependency: required for moe_align_block_size.
# Resolution order:
#   1. ALPHA_MOE_VLLM_PATH env var (caller-provided override)
#   2. already importable (installed in venv or already in sys.path)
#   3. fallback to /root/workspace/vllm (this repo's dev convention)
_vllm_env = os.environ.get("ALPHA_MOE_VLLM_PATH")
if _vllm_env:
    sys.path.insert(0, _vllm_env)
try:
    import vllm  # noqa: F401
except ImportError:
    sys.path.insert(0, "/root/workspace/vllm")
    try:
        import vllm  # noqa: F401
    except ImportError as e:
        raise ImportError(
            "jit_moe_vllm_w4a8.py requires vllm. Tried:\n"
            "  1. $ALPHA_MOE_VLLM_PATH (=" + str(_vllm_env or "<unset>") + ")\n"
            "  2. site-packages\n"
            "  3. /root/workspace/vllm (default)\n"
            "Install vllm or set ALPHA_MOE_VLLM_PATH to its source root."
        ) from e

import torch, json, traceback
import alpha_moe  # noqa: F401  (registers torch.ops.alpha_moe.*)
from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
    moe_align_block_size,
)
from alpha_moe_python.utils import pack_int4, interleave_tensor

torch.manual_seed(42)

E = {E}
N = {N}              # = 2 * I_per_partition
K = {K}              # = hidden_size
top_k = {top_k}
num_tokens = {num_tokens}
balancedness_values = {balancedness}
configs = {configs}  # list of (bm, bn, wn, st) tuples
warmup_iters = {warmup_iters}
bench_iters = {bench_iters}
scaling_factor = {scaling_factor}

# ---- Build weights ONCE in per-row per-token layout ----
w13_int8 = torch.randint(-7, 8, (E, N, K), dtype=torch.int8, device='cuda:0')
w13_packed = pack_int4(w13_int8)
w13 = interleave_tensor(w13_packed, rep=8)

w2_int8 = torch.randint(-7, 8, (E, K, N // 2), dtype=torch.int8, device='cuda:0')
w2 = pack_int4(w2_int8)

ws13 = torch.rand((E, N, K // 128), dtype=torch.float32, device='cuda:0') * 0.01 + 0.001
ws13 = interleave_tensor(ws13, rep=8)
ws2 = torch.rand((E, K, (N // 2) // 128), dtype=torch.float32, device='cuda:0') * 0.01 + 0.001

# ---- Build routing + activation ONCE per balancedness value ----
# We pre-build per-balancedness state and then sweep configs inside.
shared = []  # list of (topk_ids, topk_weights, x_q, x_scale)
for bal in balancedness_values:
    uniform = torch.ones(E - 1, device="cpu") / (E - 1)
    skewed = torch.zeros(E - 1, device="cpu"); skewed[0] = 1.0
    probs = bal * uniform + (1 - bal) * skewed
    if top_k > 1:
        topk_ids = torch.multinomial(probs, num_tokens * (top_k - 1), replacement=True)
        topk_ids = topk_ids.view(num_tokens, top_k - 1).to("cuda:0")
        topk_ids = torch.hstack(
            (topk_ids, torch.full((num_tokens, 1), E - 1, dtype=torch.int32, device='cuda:0'))
        )
    else:
        topk_ids = torch.full((num_tokens, 1), E - 1, dtype=torch.int32, device='cuda:0')
    topk_weights = torch.nn.functional.softmax(
        torch.randn((num_tokens, top_k), dtype=torch.float32, device='cuda:0'), dim=-1)
    x = torch.empty((num_tokens, K), dtype=torch.bfloat16, device='cuda:0').normal_(0, 0.05)
    x_fp = x.float()
    amax = x_fp.abs().amax(dim=-1).clamp(min=1e-12)
    x_scale = (amax / 448.0).to(torch.float32)
    x_q = (x_fp / x_scale.unsqueeze(-1)).to(torch.float8_e4m3fn)
    shared.append((topk_ids, topk_weights, x_q, x_scale, x))

# ---- Cache moe_align_block_size by bm (depends only on bm + topk_ids) ----
align_cache = {{}}
def get_aligned(bal_idx, bm):
    key = (bal_idx, bm)
    if key not in align_cache:
        topk_ids = shared[bal_idx][0]
        align_cache[key] = moe_align_block_size(topk_ids, bm, E)
    return align_cache[key]

# ---- Sweep configs ----
results = []
for (bm, bn, wn, st) in configs:
    try:
        per_bal_times = []
        for bal_idx in range(len(balancedness_values)):
            topk_ids, topk_weights, x_q, x_scale, x = shared[bal_idx]
            sorted_token_ids, expert_ids, num_tokens_post_padded = get_aligned(bal_idx, bm)
            out = torch.zeros_like(x)

            for _ in range(warmup_iters):
                torch.ops.alpha_moe.fused_moe_w4a8_up_down(
                    x_q, x_scale, w13, ws13, w2, ws2,
                    sorted_token_ids, expert_ids, num_tokens_post_padded,
                    topk_weights, out, top_k, bm, bn, wn, st, scaling_factor)
            torch.cuda.synchronize()

            se = torch.cuda.Event(enable_timing=True)
            ee = torch.cuda.Event(enable_timing=True)
            for _ in range(bench_iters):
                se.record()
                torch.ops.alpha_moe.fused_moe_w4a8_up_down(
                    x_q, x_scale, w13, ws13, w2, ws2,
                    sorted_token_ids, expert_ids, num_tokens_post_padded,
                    topk_weights, out, top_k, bm, bn, wn, st, scaling_factor)
                ee.record()
                torch.cuda.synchronize()
                per_bal_times.append(se.elapsed_time(ee) * 1000)  # us
        avg_us = sum(per_bal_times) / len(per_bal_times)
        results.append({{"bm": bm, "bn": bn, "wn": wn, "st": st, "avg_us": avg_us, "error": None}})
    except Exception as e:  # noqa: BLE001 — capture per-config crash, keep sweeping
        results.append({{"bm": bm, "bn": bn, "wn": wn, "st": st, "avg_us": None,
                         "error": (repr(e) + " | " + traceback.format_exc().splitlines()[-1])[:200]}})
        # If CUDA went bad we'd see it on the next call; let the outer driver catch it.

# Single-line JSON output for the parent to parse.
print("__RESULTS_BEGIN__")
print(json.dumps(results))
print("__RESULTS_END__")
"""


def run_batch_configs(common_args, configs, timeout):
    """Run all configs for a single batch size in one subprocess.

    Returns: list of dicts with keys bm, bn, wn, st, avg_us, error.
             If the subprocess crashed/timed out entirely, returns [] and
             prints a single line describing the global failure.
    """
    fmt = dict(common_args)
    fmt["configs"] = repr(configs)  # python literal of list of tuples
    script = WORKER_SCRIPT.format(**fmt)

    with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as f:
        f.write(script)
        script_path = f.name

    env = os.environ.copy()
    env["PYTHONPATH"] = os.getcwd()

    try:
        result = subprocess.run(
            [sys.executable, script_path],
            capture_output=True,
            text=True,
            timeout=timeout,
            env=env,
        )
        if result.returncode != 0:
            err_tail = "\n".join((result.stderr or "").strip().splitlines()[-5:])
            print(f"  !! subprocess exit={result.returncode}, stderr tail:\n{err_tail}")
            return []
        stdout = result.stdout
        if "__RESULTS_BEGIN__" not in stdout or "__RESULTS_END__" not in stdout:
            print(f"  !! malformed worker output (no markers), stdout tail:\n"
                  f"{chr(10).join(stdout.strip().splitlines()[-5:])}")
            return []
        json_line = stdout.split("__RESULTS_BEGIN__", 1)[1].split("__RESULTS_END__", 1)[0].strip()
        return json.loads(json_line)
    except subprocess.TimeoutExpired:
        print(f"  !! subprocess TIMEOUT after {timeout}s")
        return []
    except (json.JSONDecodeError, IndexError) as e:
        print(f"  !! parse_error: {e}")
        return []
    finally:
        try:
            os.unlink(script_path)
        except OSError:
            pass


def generate_configs(batch_size, block_m_values, bn_wn_values, stages_values):
    """Generate all valid (bm, bn, wn, st) configs for a given batch size."""
    configs = []
    for bm in block_m_values:
        if batch_size < bm and bm != 16:
            continue
        for bn, wn in bn_wn_values:
            for st in stages_values:
                configs.append((bm, bn, wn, st))
    return configs


if __name__ == "__main__":
    # Sanity: check vllm is reachable from the same resolution order the worker
    # uses, so we fail loudly here instead of waiting for the first subprocess.
    _vllm_env = os.environ.get("ALPHA_MOE_VLLM_PATH")
    if _vllm_env and _vllm_env not in sys.path:
        sys.path.insert(0, _vllm_env)
    try:
        import vllm  # noqa: F401
    except ImportError:
        sys.path.insert(0, "/root/workspace/vllm")
        try:
            import vllm  # noqa: F401
        except ImportError as e:
            raise SystemExit(
                "ERROR: jit_moe_vllm_w4a8.py requires vllm. Tried:\n"
                f"  1. $ALPHA_MOE_VLLM_PATH (={_vllm_env or '<unset>'})\n"
                "  2. site-packages\n"
                "  3. /root/workspace/vllm (default)\n"
                "Install vllm in the venv, or set ALPHA_MOE_VLLM_PATH to its "
                "source root before running. Original error: " + str(e)
            ) from e

    args = parse_arguments()

    top_k = args.top_k + args.shared_expert
    E = args.E + args.shared_expert

    out_config = args.out_config or (
        f"configs/moe_jit_{E}_{args.N}_{args.K}_w4a8.json"
    )

    KEY_BATCH_SIZES = [1, 16, 64, 128, 256, 512, 1024]
    FULL_BATCH_SIZES = list(range(16, 1025, 4))
    if args.batch_sizes is not None:
        batch_sizes = args.batch_sizes
    elif args.full:
        batch_sizes = FULL_BATCH_SIZES
    else:
        batch_sizes = KEY_BATCH_SIZES

    # Search space — identical to w8a8 tuner (jit_moe.py / jit_moe_vllm.py).
    # - bm: range(8, 129, 8) — full multiple-of-8 sweep.
    # - (bn, wn): kernel constraint BN*WN/2 == 128 leaves only two pairs.
    # - stages: 1..5.
    # Configs that exceed SMEM (H100 227KB) or register limits throw
    # std::runtime_error inside the kernel launcher, caught by the per-config
    # try/except in the worker; bad configs are skipped without killing the
    # subprocess.
    block_m_values = list(range(8, 129, 8))
    bn_wn_values = [(32, 8), (64, 4)]
    stages_values = [1, 2, 3, 4, 5]

    total_configs = 0
    for bs in batch_sizes:
        total_configs += len(
            generate_configs(bs, block_m_values, bn_wn_values, stages_values)
        )

    print(f"w4a8 per-row JIT Config Tuning")
    print(
        f"  Batch sizes: {len(batch_sizes)} ({batch_sizes[:6]}{'...' if len(batch_sizes) > 6 else ''})"
    )
    print(
        f"  Search space: bm={block_m_values}, bn_wn={bn_wn_values}, stages={stages_values}"
    )
    print(f"  Balancedness: {args.balancedness}")
    print(f"  Total configs to test: {total_configs}")
    print(f"  Timeout per config: {args.timeout}s")
    print(f"  Model: E={E}, N={args.N}, K={args.K}, top_k={top_k}, scaling={args.scaling_factor}")
    print()

    conf_to_save = {}

    if os.path.exists(out_config):
        with open(out_config) as f:
            existing = json.load(f)
        print(f"Loaded {len(existing)} existing configs from {out_config}")
        conf_to_save = {int(k): v for k, v in existing.items()}

    overall_start = time.time()
    configs_tested = 0
    configs_failed = 0

    for bs_idx, num_tokens in enumerate(batch_sizes):
        # Incremental: skip batch sizes that already have a saved best config.
        # Use --force to overwrite; otherwise we can iterate by extending
        # --batch-sizes and only the new ones get tuned.
        if num_tokens in conf_to_save and not args.force:
            print(
                f"[{bs_idx + 1}/{len(batch_sizes)}] batch={num_tokens}: "
                f"SKIP (already tuned, use --force to overwrite)",
                flush=True,
            )
            continue

        configs = generate_configs(
            num_tokens, block_m_values, bn_wn_values, stages_values
        )
        n_configs = len(configs)

        print(
            f"[{bs_idx + 1}/{len(batch_sizes)}] batch={num_tokens}: {n_configs} configs in one subprocess",
            flush=True,
        )

        bs_start = time.time()

        common_args = {
            "E": E,
            "N": args.N,
            "K": args.K,
            "top_k": top_k,
            "num_tokens": num_tokens,
            "balancedness": args.balancedness,
            "warmup_iters": args.warmup_iters,
            "bench_iters": args.bench_iters,
            "scaling_factor": args.scaling_factor,
        }

        # Generous wall-clock budget: setup (~25s) + n_configs * (~1.5s warmup+bench).
        batch_timeout = max(args.timeout, 30 + n_configs * 3)
        results = run_batch_configs(common_args, configs, batch_timeout)

        best_time = float("inf")
        best_config = None

        if not results:
            print(f"  => SUBPROCESS FAILED for batch={num_tokens}")
        else:
            for r in results:
                bm, bn, wn, st = r["bm"], r["bn"], r["wn"], r["st"]
                configs_tested += 1
                if r["error"] is not None or r["avg_us"] is None:
                    configs_failed += 1
                    err_short = (r["error"] or "no_data")[:80]
                    print(f"  bm={bm:2d} bn={bn:2d} wn={wn} st={st}: FAIL ({err_short})")
                else:
                    avg_us = r["avg_us"]
                    marker = ""
                    if avg_us < best_time:
                        best_time = avg_us
                        best_config = (bm, bn, wn, st)
                        marker = " *BEST*"
                    print(f"  bm={bm:2d} bn={bn:2d} wn={wn} st={st}: {avg_us:8.0f} us{marker}")

        bs_elapsed = time.time() - bs_start

        if best_config:
            bm, bn, wn, st = best_config
            conf_to_save[num_tokens] = {
                "block_m": bm,
                "block_n": bn,
                "warp_n": wn,
                "stages": st,
                "avg_us": best_time,
            }
            print(
                f"  => BEST: bm={bm} bn={bn} wn={wn} st={st} = {best_time:.0f} us  ({bs_elapsed:.1f}s)"
            )
        else:
            print(f"  => NO valid configs ({bs_elapsed:.1f}s)")

        # Save incrementally after each batch size.
        os.makedirs(os.path.dirname(out_config), exist_ok=True)
        with open(out_config, "w") as f:
            json.dump(conf_to_save, f, indent=4, sort_keys=True)

    overall_elapsed = time.time() - overall_start
    print(
        f"\nDone in {overall_elapsed:.0f}s. Tested {configs_tested} configs ({configs_failed} failed)."
    )
    print(f"Config saved to {out_config}")
    print(f"Results:\n{json.dumps(conf_to_save, indent=2, sort_keys=True)}")
