#!/usr/bin/env python3
"""Example: solve math problems with Best-of-N against a running SkyRL/vLLM policy server
+ a local PRM. Same CLI shape as run_particle_filtering.py -- see best_of_n.py for how this
method differs from particle filtering (PRM signal used once, at the end, instead of after
every step).

Prerequisites: same as run_particle_filtering.py -- `uv pip install reward_hub`, a policy
vLLM server running (run_policy_server.sh, default 127.0.0.1:8001).

Run (from this directory):
  uv run --extra vllm python run_best_of_n.py \
      --dataset math500 --num-problems 50 --budget 8 --concurrency 4 --out results.jsonl
"""

import argparse
import asyncio

from best_of_n import BestOfN, SelectionMethod
from language_model import StepLanguageModel, StepLMConfig
from reward_model import ProcessRewardModel, ProcessRewardModelConfig
from run_particle_filtering import (
    DATASET_LOADERS,
    DEFAULT_POLICY_MODEL,
    DEFAULT_PRM_MODEL,
    STEP_BY_STEP_SYSTEM_PROMPT,
    load_problems,
)

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "experiments_prefix_free_rl"))
from common import is_correct, jdump  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy-endpoint", default="127.0.0.1:8001", help="host:port of the policy vLLM server")
    parser.add_argument("--policy-model", default=DEFAULT_POLICY_MODEL)
    parser.add_argument("--prm-model", default=DEFAULT_PRM_MODEL)
    parser.add_argument(
        "--prm-backend",
        default="vllm",
        choices=["vllm", "hf"],
        help="'vllm' (default, fast) is placed via CUDA_VISIBLE_DEVICES, not --prm-device -- "
        "see reward_model.py's GPU-placement caveat. Use 'hf' for explicit --prm-device control.",
    )
    parser.add_argument("--prm-device", default="cuda:0", help="only used when --prm-backend=hf")
    parser.add_argument("--budget", type=int, default=8, help="number of sampled completions (N)")
    parser.add_argument("--max-tokens", type=int, default=4096, help="cap on tokens per single-shot completion")
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument(
        "--selection",
        default="prm",
        choices=[m.value for m in SelectionMethod],
        help="'prm' (default): pick the completion the PRM scores highest. 'majority': "
        "self-consistency, pick the modal \\boxed{} answer instead.",
    )
    parser.add_argument(
        "--dataset",
        default="smoke",
        help="'smoke' (default) is the fixed TEST_PROMPTS list, ungraded. 'math500'/'math-hard' "
        f"pull real (problem, ground_truth) pairs and report accuracy. Anything else naming an "
        "existing file is loaded as a local JSONL pool of {uid, question, answer, ...} rows "
        f"(see run_particle_filtering.load_file()). Named loaders: {list(DATASET_LOADERS)}.",
    )
    parser.add_argument("--num-problems", type=int, default=20, help="only used for --dataset math500/math-hard/<file>")
    parser.add_argument(
        "--concurrency", type=int, default=1, help="number of problems to run Best-of-N on concurrently"
    )
    parser.add_argument(
        "--num-chains",
        type=int,
        default=1,
        help="independent Best-of-N runs per problem (default 1 = old behavior). These are "
        "i.i.d. draws, NOT combined into one answer -- >1 just averages correctness across "
        "every (problem, chain) pair, for a lower-variance estimate of accuracy at this "
        "budget than a single run per problem gives you. NOTE: total concurrent chains in "
        "flight is roughly --concurrency x --num-chains, since the semaphore below bounds "
        "problems, not individual chains.",
    )
    parser.add_argument("--out", default=None, help="optional path to write per-problem results as jsonl")
    return parser.parse_args()


async def main():
    args = parse_args()

    lm = StepLanguageModel(
        StepLMConfig(
            endpoint=args.policy_endpoint,
            model_name=args.policy_model,
            system_prompt=STEP_BY_STEP_SYSTEM_PROMPT,
        )
    )
    prm = ProcessRewardModel(
        ProcessRewardModelConfig(model_name=args.prm_model, backend=args.prm_backend, device=args.prm_device)
    )
    scaling_alg = BestOfN(prm, selection=args.selection, max_tokens=args.max_tokens, temperature=args.temperature)

    problems = load_problems(args.dataset, args.num_problems)

    print(f"Policy:     {args.policy_model} @ {args.policy_endpoint}")
    prm_placement = args.prm_device if args.prm_backend == "hf" else "CUDA_VISIBLE_DEVICES"
    print(f"PRM:        {args.prm_model} ({args.prm_backend} backend) on {prm_placement}")
    print(f"Budget:     {args.budget} samples, selection={args.selection}")
    print(f"Num chains: {args.num_chains}")
    print(f"Dataset:    {args.dataset} ({len(problems)} problems)\n")

    sem = asyncio.Semaphore(args.concurrency)

    async def run_one(idx: int, row: dict) -> dict:
        async with sem:
            # num_chains independent, i.i.d. Best-of-N runs on the SAME problem -- NOT
            # combined into one answer. Just repeated draws so the accuracy estimate below
            # averages over more samples (lower variance) than one run per problem.
            responses = await asyncio.gather(
                *(scaling_alg.ainfer(lm, row["question"], budget=args.budget) for _ in range(args.num_chains))
            )
            if row["answer"] is None:
                print(f"[{idx + 1}/{len(problems)}] {row['uid']}: n/a (no ground truth)")
                return {**row, "responses": responses, "chain_correct": []}
            chain_correct = [is_correct(r, row["answer"]) for r in responses]
            print(f"[{idx + 1}/{len(problems)}] {row['uid']}: {sum(chain_correct)}/{len(chain_correct)} correct")
            return {**row, "responses": responses, "chain_correct": chain_correct}

    results = await asyncio.gather(*(run_one(i, row) for i, row in enumerate(problems)))

    all_chain = [c for r in results for c in r["chain_correct"]]
    if all_chain:
        n_correct = sum(all_chain)
        n_graded_problems = sum(1 for r in results if r["chain_correct"])
        print(
            f"\nAccuracy: {n_correct}/{len(all_chain)} = {n_correct / len(all_chain):.1%}  "
            f"({n_graded_problems} problems x {args.num_chains} chains)"
        )
    else:
        print("\nNo ground truth to grade against (--dataset smoke) -- pass --dataset math500 for accuracy.")

    if args.out:
        jdump(results, args.out)
        print(f"Wrote {len(results)} results -> {args.out}")


if __name__ == "__main__":
    asyncio.run(main())
