#!/usr/bin/env python3
"""Example: solve math problems with particle filtering against a running SkyRL/vLLM
policy server + a local PRM. Mirrors its_hub's own example
(its_hub/examples/test_math_example.py) -- see README.md for the full mapping.

Prerequisites:
  1. `uv pip install reward_hub` (PRM scoring; no extras -- see reward_model.py docstring
     for why the vllm-backed PRM works against this repo's pinned vllm==0.13.0 without
     upgrading anything, and for the CUDA_VISIBLE_DEVICES gotcha if you pin the PRM to a
     non-default GPU).
  2. A policy vLLM server running -- see run_policy_server.sh. Default here assumes
     127.0.0.1:8001, matching examples/remote_inference_engine/run_vllm_server.sh's
     convention elsewhere in this repo.

Run (from this directory):
  uv run --isolated --extra vllm python run_particle_filtering.py
"""

import argparse
import asyncio
import os
import sys

from language_model import StepLanguageModel, StepLMConfig
from particle_filtering import ParticleFiltering
from reward_model import ProcessRewardModel, ProcessRewardModelConfig
from step_generation import StepGeneration

# Reuse experiments_prefix_free_rl's math-answer verifier (math_verify-backed symbolic
# equivalence, plus the last-\boxed{}-wins / threaded-timeout fixes already worked out
# there) instead of writing a second grader. See that module's docstrings for why a naive
# string match on the boxed answer is not good enough (0.5 vs \frac{1}{2}, etc.).
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "experiments_prefix_free_rl"))
from common import extract_boxed_answer, is_correct, jdump, jload  # noqa: E402

# Matches experiments_prefix_free_rl/common.py's POLICY_MODEL. Note this differs from the
# paper/its_hub's own default (Qwen/Qwen2.5-Math-1.5B-Instruct, a math-finetuned variant) --
# see README.md ("Model choice") for why we're using the non-math checkpoint here instead.
DEFAULT_POLICY_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
DEFAULT_PRM_MODEL = "Qwen/Qwen2.5-Math-PRM-7B"

# its_hub's SAL_STEP_BY_STEP_SYSTEM_PROMPT (its_hub/core/utils.py) -- nudges the policy to
# emit "## Step N: ..." paragraphs so that splitting on step_token="\n\n" produces
# reasoning-sized chunks instead of arbitrary line breaks.
STEP_BY_STEP_SYSTEM_PROMPT = (
    "Solve the following math problem efficiently and clearly:\n\n"
    "- For simple problems (2 steps or fewer):\n"
    "Provide a concise solution with minimal explanation.\n\n"
    "- For complex problems (3 steps or more):\n"
    "Use this step-by-step format:\n\n"
    "## Step 1: [Concise description]\n"
    "[Brief explanation and calculations]\n\n"
    "## Step 2: [Concise description]\n"
    "[Brief explanation and calculations]\n\n"
    "...\n\n"
    "Regardless of the approach, always conclude with:\n\n"
    "Therefore, the final answer is: $\\boxed{answer}$. I hope it is correct.\n\n"
    "Where [answer] is just the final number or expression that solves the problem."
)

TEST_PROMPTS = [
    "What is 2+2? Show your steps.",
    "Solve the quadratic equation x^2 + 5x + 6 = 0. Show your steps.",
    "Find the derivative of f(x) = x^2 + 3x + 2. Show your steps.",
    "Let a be a positive real number such that all the roots of x^3 + ax^2 + ax + 1 = 0 "
    "are real. Find the smallest possible value of a.",
]


def load_smoke() -> list[dict]:
    """The fixed TEST_PROMPTS above -- no ground truth, so accuracy is left ungraded.
    Good for checking the policy-server/PRM plumbing works end-to-end without a dataset
    download; use --dataset math500/math-hard to actually measure accuracy."""
    return [{"uid": f"smoke-{i}", "question": p, "answer": None} for i, p in enumerate(TEST_PROMPTS)]


def load_math500(n: int) -> list[dict]:
    """HuggingFaceH4/MATH-500's test split -- 500 problems, `answer` field is the raw
    ground truth (no boxed-extraction needed). Same source 01_filter_hard.py's commented-out
    alternative loader uses."""
    from datasets import load_dataset

    ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
    rows = [{"uid": r["unique_id"], "question": r["problem"], "answer": r["answer"]} for r in ds if r["answer"]]
    return rows[:n]


def load_math_hard(n: int) -> list[dict]:
    """lighteval/MATH-Hard's train split, filtered to Level 5 -- same pool
    01_filter_hard.py uses. No separate `answer` field; ground truth is extracted from the
    trailing \\boxed{} in the `solution` column via common.extract_boxed_answer()."""
    from datasets import load_dataset

    ds = load_dataset("lighteval/MATH-Hard", "default", split="train")
    ds = ds.filter(lambda r: r["level"] == "Level 5")
    rows = []
    for i, r in enumerate(ds):
        ans = extract_boxed_answer(r["solution"])
        if ans:
            rows.append({"uid": f"mathhard-{i}", "question": r["problem"], "answer": ans})
        if len(rows) >= n:
            break
    return rows


def load_file(path: str, n: int) -> list[dict]:
    """Local JSONL file, one record per line with (at least) "uid", "question", "answer" --
    e.g. a filtered/offline-generated pool like experiments_prefix_free_rl/01_filter_hard.py's
    output, or a light-eval pass@k dump. Any other fields on each row (hard_at, trace,
    source_model, attempts_to_hit, ...) are dropped -- only {uid, question, answer} is kept,
    matching every other loader's row shape."""
    rows = jload(path)
    out = []
    for r in rows:
        missing = {"uid", "question", "answer"} - r.keys()
        assert not missing, f"{path}: row missing required field(s) {missing}: {r}"
        out.append({"uid": r["uid"], "question": r["question"], "answer": r["answer"]})
    return out[:n]


DATASET_LOADERS = {"smoke": lambda n: load_smoke()[:n], "math500": load_math500, "math-hard": load_math_hard}


def load_problems(dataset: str, n: int) -> list[dict]:
    """Dispatches --dataset to a named loader in DATASET_LOADERS, or -- if it names an
    existing file instead -- to load_file() above. This is what lets --dataset take either
    'math500'/'math-hard'/'smoke' or a path to a local JSONL pool interchangeably."""
    if dataset in DATASET_LOADERS:
        return DATASET_LOADERS[dataset](n)
    if os.path.isfile(dataset):
        return load_file(dataset, n)
    raise SystemExit(
        f"--dataset {dataset!r}: not a known loader ({list(DATASET_LOADERS)}) and not an existing file"
    )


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
    parser.add_argument("--budget", type=int, default=8, help="number of particles")
    parser.add_argument("--max-steps", type=int, default=64)
    parser.add_argument(
        "--dataset",
        default="smoke",
        help="'smoke' (default) is the fixed TEST_PROMPTS list, ungraded. 'math500'/'math-hard' "
        f"pull real (problem, ground_truth) pairs and report accuracy. Anything else naming an "
        "existing file is loaded as a local JSONL pool of {uid, question, answer, ...} rows "
        f"(see load_file()). Named loaders: {list(DATASET_LOADERS)}.",
    )
    parser.add_argument("--num-problems", type=int, default=20, help="only used for --dataset math500/math-hard/<file>")
    parser.add_argument(
        "--concurrency", type=int, default=1, help="number of problems to run particle filtering on concurrently"
    )
    parser.add_argument(
        "--num-chains",
        type=int,
        default=1,
        help="independent particle-filtering runs per problem (default 1 = old behavior). "
        "These are i.i.d. draws, NOT combined into one answer -- >1 just averages "
        "correctness across every (problem, chain) pair, for a lower-variance estimate of "
        "accuracy at this budget than a single run per problem gives you. NOTE: total "
        "concurrent chains in flight is roughly --concurrency x --num-chains, since the "
        "semaphore below bounds problems, not individual chains.",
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
    sg = StepGeneration(step_token="\n\n", max_steps=args.max_steps, stop_token=r"\boxed")
    prm = ProcessRewardModel(
        ProcessRewardModelConfig(
            model_name=args.prm_model, backend=args.prm_backend, device=args.prm_device
        )
    )
    scaling_alg = ParticleFiltering(sg, prm)

    problems = load_problems(args.dataset, args.num_problems)

    print(f"Policy:     {args.policy_model} @ {args.policy_endpoint}")
    prm_placement = args.prm_device if args.prm_backend == "hf" else "CUDA_VISIBLE_DEVICES"
    print(f"PRM:        {args.prm_model} ({args.prm_backend} backend) on {prm_placement}")
    print(f"Budget:     {args.budget} particles, max {args.max_steps} steps")
    print(f"Num chains: {args.num_chains}")
    print(f"Dataset:    {args.dataset} ({len(problems)} problems)\n")

    sem = asyncio.Semaphore(args.concurrency)

    async def run_one(idx: int, row: dict) -> dict:
        async with sem:
            # num_chains independent, i.i.d. particle-filtering runs on the SAME problem --
            # NOT combined into one answer. Just repeated draws so the accuracy estimate
            # below averages over more samples (lower variance) than one run per problem.
            # Each response is already the full transcript is_correct() expects (generated
            # from scratch, no prefix).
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
