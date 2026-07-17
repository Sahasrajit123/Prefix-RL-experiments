#!/usr/bin/env python3
"""Tabular comparison: Particle Filtering vs. Best-of-N (its own baseline in "Sample, Don't
Search" -- see README.md) across a sweep of particle/sample budgets N, on a real MATH
dataset.

Both methods share the SAME PRM instance/config to select a final answer -- the only thing
that differs is *when* that PRM signal gets used: once at the very end for Best-of-N
(best_of_n.py) vs. after every step for particle filtering (particle_filtering.py). So any
accuracy delta in the table isolates the effect of the resampling schedule, not a
model/PRM swap.

NOT apples-to-apples on compute: at the same N, particle filtering issues far more PRM
scoring calls and generation requests than Best-of-N does (N particles x up to --max-steps
steps each, vs. N single-shot completions for Best-of-N) -- N here matches the paper's own
x-axis convention (particles / samples), not a FLOPs-matched budget. The per-method
wall-clock printed alongside each row is the roughest proxy for that available here.

Prerequisites: same as run_particle_filtering.py -- `uv pip install reward_hub`, a policy
vLLM server running (run_policy_server.sh).

Run (from this directory):
  uv run --isolated --extra vllm python run_benchmark.py \
      --dataset math500 --num-problems 50 --budgets 4,8,16,32 --concurrency 4
"""

import argparse
import asyncio
import csv
import logging
import os
import sys
import time

from tqdm import tqdm

from best_of_n import BestOfN
from language_model import StepLanguageModel, StepLMConfig
from particle_filtering import ParticleFiltering
from reward_model import ProcessRewardModel, ProcessRewardModelConfig
from run_particle_filtering import (
    DATASET_LOADERS,
    DEFAULT_POLICY_MODEL,
    DEFAULT_PRM_MODEL,
    STEP_BY_STEP_SYSTEM_PROMPT,
    load_problems,
)
from step_generation import StepGeneration

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "experiments_prefix_free_rl"))
from common import is_correct, jdump  # noqa: E402

METHODS = ("pf", "bon")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--policy-endpoint", default="127.0.0.1:8001")
    parser.add_argument("--policy-model", default=DEFAULT_POLICY_MODEL)
    parser.add_argument(
        "--policy-max-concurrency",
        type=int,
        default=256,
        help="cap on concurrent HTTP requests to the policy server, globally across every "
        "problem/chain -- see StepLMConfig.max_concurrency's docstring. Match this to the "
        "policy server's own --max-num-seqs (run_policy_server.sh) to avoid silently "
        "throttling generation below what the server can actually handle.",
    )
    parser.add_argument("--prm-model", default=DEFAULT_PRM_MODEL)
    parser.add_argument("--prm-backend", default="vllm", choices=["vllm", "hf"])
    parser.add_argument("--prm-device", default="cuda:0", help="only used when --prm-backend=hf")
    parser.add_argument(
        "--prm-gpu-memory-utilization",
        type=float,
        default=0.8,
        help="only used when --prm-backend=vllm -- fraction of the PRM's GPU to reserve. "
        "Lower this to fit the PRM alongside another tenant's job on a shared GPU (this is a "
        "shared cluster); 0.8 is the reward_hub default and fine on a GPU dedicated to this "
        "process.",
    )
    parser.add_argument(
        "--prm-window-max-tokens",
        type=int,
        default=0,
        help="PF only -- 0 (default) scores the full trajectory-so-far every step, matching "
        "the reference paper. N>0 caps what the PRM sees to the question plus as many "
        "trailing steps as fit under N tokens (adaptive, not a fixed step count) -- a "
        "mitigation for trajectories that exceed the PRM's native context window (observed "
        "real runs at ~16k tokens vs. this PRM's 4096 hard limit). See reward_model.py's "
        "ProcessRewardModelConfig.window_max_tokens docstring.",
    )
    parser.add_argument("--max-steps", type=int, default=32, help="PF only -- cap on step count per particle")
    parser.add_argument(
        "--max-tokens", type=int, default=4096, help="Best-of-N only -- cap on tokens per single-shot completion"
    )
    parser.add_argument(
        "--resample-every",
        type=int,
        default=1,
        help="PF only -- score/resample every K-th step instead of every step. 1 (default) "
        "matches the reference algorithm this benchmark compares against BoN with (see "
        "module docstring: PF resamples every step, BoN only at the end) -- K>1 is a "
        "deliberate departure from that to cut PRM compute (each score call re-scores the "
        "whole trajectory-so-far, so total PRM compute scales roughly with steps^2; scoring "
        "every K-th step cuts that to roughly 1/K), at the cost of letting particles drift "
        "up to K steps before being pruned/duplicated. Changes what 'PF' means in the results "
        "table versus K=1.",
    )
    parser.add_argument(
        "--step-max-tokens",
        type=int,
        default=None,
        help="PF only -- cap on tokens generated for a SINGLE step. None (default) is "
        "unbounded -- see run_particle_filtering.py's --step-max-tokens help for why this "
        "matters (a single step can otherwise degenerate into a huge repetition loop).",
    )
    parser.add_argument(
        "--log-steps",
        action="store_true",
        help="PF only -- log per-step progress (current_step/max_steps, particles still "
        "active, scored vs skipped) for every chain, to --log-steps-file (NOT the terminal). "
        "Off by default -- turn on when a run looks stuck and you want to confirm "
        "trajectories are still genuinely progressing.",
    )
    parser.add_argument(
        "--log-steps-file",
        default="particle_filtering_steps.log",
        help="only used when --log-steps is set -- file path per-step progress is written to.",
    )
    parser.add_argument("--budgets", default="4,8,16,32", help="comma-separated particle/sample counts to sweep")
    parser.add_argument("--methods", default=",".join(METHODS), help=f"comma-separated subset of {METHODS}")
    parser.add_argument(
        "--dataset",
        default="math500",
        help=f"named loader ({list(DATASET_LOADERS)}) or a path to a local JSONL pool of "
        "{uid, question, answer, ...} rows (see run_particle_filtering.load_file()).",
    )
    parser.add_argument("--num-problems", type=int, default=300)
    parser.add_argument(
        "--num-chains",
        type=int,
        default=1,
        help="independent, i.i.d. runs per (problem, budget, method) -- NOT combined into "
        "one answer, just averaged with every other (problem, chain) pair for a "
        "lower-variance accuracy estimate at that budget. See run_particle_filtering.py's "
        "--num-chains for the same idea. Applies to both methods.",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=4,
        help="problems run concurrently per (budget, method) sweep point. The real "
        "bottleneck is usually the single in-process PRM engine, not the remote policy "
        "server -- start low (2-4) and raise it only after confirming the PRM backend "
        "handles concurrent scoring calls cleanly on this box.",
    )
    parser.add_argument(
        "--shard-label",
        default="",
        help="prefix embedded directly in every printed problem-completion/progress-bar "
        "line (e.g. 'gpu2') -- unlike the multi-GPU wrapper's stream-level [gpu=N] prefix, "
        "this is baked into the text itself, so it survives tqdm's carriage-return redraws "
        "instead of sometimes visually disappearing. Set automatically by "
        "run_benchmark_multi_gpu.py; empty (no prefix) when run standalone.",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="path to write the sweep as CSV. Defaults to inference_time_sweep_k{resample-every}.csv "
        "-- the resample-every value is embedded since different values are logically "
        "different results, not just faster/slower runs of the same experiment.",
    )
    parser.add_argument(
        "--out-jsonl-dir",
        default=None,
        help="dir to dump per-(budget,method) jsonl detail. Defaults to "
        "inference_time_sweep_jsonl_k{resample-every} -- same reasoning as --out.",
    )
    return parser.parse_args()


async def eval_method(
    infer_fn, lm, problems, budget: int, num_chains: int, concurrency: int, label: str, shard_label: str = ""
) -> dict:
    """Runs `infer_fn(lm, prompt, budget)` over `problems`, num_chains independent times each
    per problem -- i.i.d. draws, NOT combined into one answer. Accuracy is the mean
    correctness across every (problem, chain) pair, concurrency-bounded by `concurrency`
    problems in flight at once. Returns accuracy, total graded (problem, chain) samples, and
    per-problem detail."""
    sem = asyncio.Semaphore(concurrency)
    tag = f"[{shard_label}] " if shard_label else ""
    pbar = tqdm(total=len(problems), desc=f"{tag}[budget={budget:>3}] {label:>4}")
    graded = 0
    correct = 0

    async def run_one(row: dict) -> dict:
        nonlocal graded, correct
        async with sem:
            responses = await asyncio.gather(*(infer_fn(lm, row["question"], budget) for _ in range(num_chains)))
            if row["answer"] is None:
                result = {**row, "responses": responses, "chain_correct": []}
                pbar.write(f"  {tag}[budget={budget:>3}] {label:>4}: {row['uid']:<20} ungraded (no ground truth)")
            else:
                chain_correct = [is_correct(r, row["answer"]) for r in responses]
                result = {**row, "responses": responses, "chain_correct": chain_correct}
                graded += len(chain_correct)
                correct += sum(chain_correct)
                marks = "".join("✓" if c else "✗" for c in chain_correct)
                pbar.write(
                    f"  {tag}[budget={budget:>3}] {label:>4}: {row['uid']:<20} {marks} "
                    f"({sum(chain_correct)}/{len(chain_correct)})  acc_so_far={correct / graded:.1%}"
                )
        pbar.update(1)
        return result

    results = await asyncio.gather(*(run_one(r) for r in problems))
    pbar.close()
    all_chain = [c for r in results for c in r["chain_correct"]]
    return {
        "accuracy": (sum(all_chain) / len(all_chain)) if all_chain else float("nan"),
        "n_graded": len(all_chain),
        "results": results,
    }


async def main():
    args = parse_args()
    if args.out is None:
        args.out = f"inference_time_sweep_k{args.resample_every}.csv"
    if args.out_jsonl_dir is None:
        args.out_jsonl_dir = f"inference_time_sweep_jsonl_k{args.resample_every}"

    budgets = [int(b) for b in args.budgets.split(",")]
    methods = [m for m in args.methods.split(",") if m]
    for m in methods:
        assert m in METHODS, f"unknown method {m!r}, expected one of {METHODS}"

    lm = StepLanguageModel(
        StepLMConfig(
            endpoint=args.policy_endpoint,
            model_name=args.policy_model,
            system_prompt=STEP_BY_STEP_SYSTEM_PROMPT,
            max_concurrency=args.policy_max_concurrency,
        )
    )
    sg = StepGeneration(
        step_token="\n\n",
        max_steps=args.max_steps,
        stop_token=r"\boxed",
        max_completion_tokens=args.step_max_tokens,
    )
    prm = ProcessRewardModel(
        ProcessRewardModelConfig(
            model_name=args.prm_model,
            backend=args.prm_backend,
            device=args.prm_device,
            gpu_memory_utilization=args.prm_gpu_memory_utilization,
            window_max_tokens=args.prm_window_max_tokens,
        )
    )

    if args.log_steps:
        # Set up AFTER the above constructions, not before: ProcessRewardModel's __init__
        # lazily imports reward_hub -> vllm, and something in vllm's own import chain (likely
        # via ray, which it uses for multiprocessing) silently closes any FileHandler stream
        # that already existed -- confirmed directly: a handler created before `import vllm`
        # has its .stream set to None afterward, with no exception raised, so every write
        # after that point silently goes nowhere while the logger object itself still looks
        # fully configured (handlers list, level, disabled all unchanged). Setting the handler
        # up after these imports have already happened avoids it entirely.
        #
        # propagate=False keeps this off the terminal entirely -- otherwise it would also
        # bubble up to the root logger, which (if anything else in the process configures a
        # StreamHandler) could print it anyway, defeating the point of --log-steps-file.
        pf_logger = logging.getLogger("particle_filtering")
        pf_logger.setLevel(logging.INFO)
        pf_logger.propagate = False
        handler = logging.FileHandler(args.log_steps_file, mode="w")  # fresh file per run, not appended
        handler.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
        pf_logger.addHandler(handler)
        print(f"Step-by-step PF progress -> {args.log_steps_file}")

    pf = ParticleFiltering(sg, prm, resample_every=args.resample_every, log_steps=args.log_steps)
    bon = BestOfN(prm, max_tokens=args.max_tokens)
    infer_fns = {"pf": pf.ainfer, "bon": bon.ainfer}

    problems = load_problems(args.dataset, args.num_problems)
    if not any(r["answer"] is not None for r in problems):
        raise SystemExit("--dataset smoke has no ground truth to benchmark against -- use math500 or math-hard.")

    print(f"Policy:     {args.policy_model} @ {args.policy_endpoint}")
    prm_placement = args.prm_device if args.prm_backend == "hf" else "CUDA_VISIBLE_DEVICES"
    print(f"PRM:        {args.prm_model} ({args.prm_backend} backend) on {prm_placement}")
    print(f"Dataset:    {args.dataset} ({len(problems)} problems)")
    print(f"Budgets:    {budgets}")
    print(f"Methods:    {methods}")
    print(f"Num chains: {args.num_chains}")
    print(f"Concurrency: {args.concurrency} problems in flight per sweep point\n")

    rows = []
    if args.out_jsonl_dir:
        os.makedirs(args.out_jsonl_dir, exist_ok=True)

    for budget in budgets:
        row = {"budget": budget}
        for method in methods:
            t0 = time.monotonic()
            summary = await eval_method(
                infer_fns[method],
                lm,
                problems,
                budget,
                args.num_chains,
                args.concurrency,
                method.upper(),
                shard_label=args.shard_label,
            )
            elapsed = time.monotonic() - t0
            row[f"{method}_acc"] = summary["accuracy"]
            row[f"{method}_n"] = summary["n_graded"]
            row[f"{method}_seconds"] = round(elapsed, 1)
            print(
                f"[budget={budget:>3}] {method.upper():>4}: acc={summary['accuracy']:.1%} "
                f"(n={summary['n_graded']} = {len(problems)} problems x {args.num_chains} chains, {elapsed:.0f}s)"
            )
            if args.out_jsonl_dir:
                path = os.path.join(args.out_jsonl_dir, f"{method}_n{budget}.jsonl")
                jdump(summary["results"], path)
        rows.append(row)

    print("\n| N | " + " | ".join(f"{m.upper()} acc" for m in methods) + " |")
    print("|---|" + "---|" * len(methods))
    for row in rows:
        print("| " + str(row["budget"]) + " | " + " | ".join(f"{row[f'{m}_acc']:.1%}" for m in methods) + " |")

    if args.out:
        with open(args.out, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"\nWrote sweep -> {args.out}")


if __name__ == "__main__":
    asyncio.run(main())
