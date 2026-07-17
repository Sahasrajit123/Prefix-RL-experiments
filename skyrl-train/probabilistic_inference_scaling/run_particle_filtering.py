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

Per-chain marks in the "[i/N] uid: k/n correct  [...]" progress lines and in the final
accuracy line's "wrong breakdown" (see format_accuracy() below):
  v = correct
  x = answered (emitted \\boxed{...}) but wrong
  o = no boxed answer at all -- almost always means the chain got forced to stop at
      --max-steps before ever reaching \\boxed (see step_generation.py's _is_stopped),
      not a confidently-wrong answer.
"""

import argparse
import asyncio
import json
import logging
import os
import sys

from language_model import StepLanguageModel, StepLMConfig
from particle_filtering import EntropicParticleFiltering, ParticleFiltering
from reward_model import ProcessRewardModel, ProcessRewardModelConfig
from step_generation import StepGeneration

# Reuse experiments_prefix_free_rl's math-answer verifier (math_verify-backed symbolic
# equivalence, plus the last-\boxed{}-wins / threaded-timeout fixes already worked out
# there) instead of writing a second grader. See that module's docstrings for why a naive
# string match on the boxed answer is not good enough (0.5 vs \frac{1}{2}, etc.).
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "experiments_prefix_free_rl"))
from common import extract_boxed_answer, is_correct, jload  # noqa: E402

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


def load_math500(n: int, start: int = 0) -> list[dict]:
    """HuggingFaceH4/MATH-500's test split -- 500 problems, `answer` field is the raw
    ground truth (no boxed-extraction needed). Same source 01_filter_hard.py's commented-out
    alternative loader uses."""
    from datasets import load_dataset

    ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
    rows = [{"uid": r["unique_id"], "question": r["problem"], "answer": r["answer"]} for r in ds if r["answer"]]
    return rows[start : start + n]


def load_math_hard(n: int, start: int = 0) -> list[dict]:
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
        if len(rows) >= start + n:
            break
    return rows[start : start + n]


def load_file(path: str, n: int, start: int = 0) -> list[dict]:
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
    return out[start : start + n]


DATASET_LOADERS = {
    "smoke": lambda n, start=0: load_smoke()[start : start + n],
    "math500": load_math500,
    "math-hard": load_math_hard,
}


def format_accuracy(results: list[dict], num_chains: int, label: str = "Accuracy", extra: str = "") -> str:
    """Builds the accuracy summary line, plus a breakdown of the wrong chains into "no boxed
    answer" (the particle never emitted \\boxed{} -- almost always because it got forced to
    stop at --max-steps before reaching one, see step_generation.py's _is_stopped) vs "wrong
    answer" (it did answer, just not correctly). These look identical in a bare accuracy
    number but call for very different fixes (raise --max-steps vs. improve the policy/PRM),
    so worth separating on every print rather than only on request."""
    all_chain = [c for r in results for c in r["chain_correct"]]
    if not all_chain:
        return "\nNo ground truth to grade against (--dataset smoke) -- pass --dataset math500 for accuracy."
    all_has_answer = [a for r in results for a in r["chain_has_answer"]]
    n_correct = sum(all_chain)
    n_no_answer = sum(1 for c, a in zip(all_chain, all_has_answer) if not c and not a)
    n_wrong_answer = len(all_chain) - n_correct - n_no_answer
    n_graded_problems = sum(1 for r in results if r["chain_correct"])
    return (
        f"\n{label}: {n_correct}/{len(all_chain)} = {n_correct / len(all_chain):.1%}  "
        f"({n_graded_problems} problems x {num_chains} chains{extra}) -- wrong breakdown: "
        f"{n_no_answer} no boxed answer (likely hit --max-steps), {n_wrong_answer} wrong answer"
    )


def load_problems(dataset: str, n: int, start: int = 0) -> list[dict]:
    """Dispatches --dataset to a named loader in DATASET_LOADERS, or -- if it names an
    existing file instead -- to load_file() above. This is what lets --dataset take either
    'math500'/'math-hard'/'smoke' or a path to a local JSONL pool interchangeably.

    start skips the first `start` problems in the pool before taking `n` -- e.g. start=100,
    n=50 gets problems [100:150], not [0:50]. Useful to resume past a slice you already ran
    (see --start-index) without re-running problems you already have results for."""
    if dataset in DATASET_LOADERS:
        return DATASET_LOADERS[dataset](n, start)
    if os.path.isfile(dataset):
        return load_file(dataset, n, start)
    raise SystemExit(
        f"--dataset {dataset!r}: not a known loader ({list(DATASET_LOADERS)}) and not an existing file"
    )


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy-endpoint", default="127.0.0.1:8001", help="host:port of the policy vLLM server")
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
    parser.add_argument(
        "--prm-backend",
        default="vllm",
        choices=["vllm", "hf"],
        help="'vllm' (default, fast) is placed via CUDA_VISIBLE_DEVICES, not --prm-device -- "
        "see reward_model.py's GPU-placement caveat. Use 'hf' for explicit --prm-device control.",
    )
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
        help="0 (default) scores the full trajectory-so-far every step, matching the "
        "reference paper. N>0 caps what the PRM sees to the question plus as many trailing "
        "steps as fit under N tokens (adaptive, not a fixed step count) -- a mitigation for "
        "trajectories that exceed the PRM's native context window (observed real runs at "
        "~16k tokens vs. this PRM's 4096 hard limit). See reward_model.py's "
        "ProcessRewardModelConfig.window_max_tokens docstring.",
    )
    parser.add_argument("--budget", type=int, default=8, help="number of particles")
    parser.add_argument("--max-steps", type=int, default=64)
    parser.add_argument(
        "--resample-every",
        type=int,
        default=1,
        help="score/resample every K-th step instead of every step. 1 (default) is the "
        "reference PF algorithm (resample after every step); K>1 cuts PRM compute (roughly "
        "1/K of it, since each score call re-scores the whole trajectory-so-far) at the cost "
        "of letting particles drift up to K steps before being pruned/duplicated.",
    )
    parser.add_argument(
        "--entropic",
        action="store_true",
        help="use EntropicParticleFiltering instead of plain ParticleFiltering. Softens "
        "resampling (temperature > 1, systematic resampling) early on when ESS is low, "
        "instead of always doing a raw softmax(PRM score) draw -- guards against the whole "
        "particle population collapsing onto 1-2 early particles before the PRM has seen "
        "enough of the reasoning to trust its signal. Off by default (plain ParticleFiltering, "
        "matching every run so far).",
    )
    parser.add_argument(
        "--step-max-tokens",
        type=int,
        default=None,
        help="cap on tokens generated for a SINGLE step (one '\\n\\n'-separated chunk). None "
        "(default) is unbounded -- no cap existed anywhere before this, so a step relies "
        "purely on the model choosing to emit the step boundary itself. Real runs have hit a "
        "step degenerating into a repeated-token loop tens of thousands of characters long, "
        "burning the whole trajectory's budget while --max-steps only ticks down by 1. Clean, "
        "non-degenerate steps observed in practice run ~20-90 tokens; a couple hundred leaves "
        "headroom while bounding how much damage one bad step can do.",
    )
    parser.add_argument(
        "--log-steps",
        action="store_true",
        help="log per-step progress (current_step/max_steps, particles still active, "
        "scored vs skipped) for every chain, to --log-steps-file (NOT the terminal). Off by "
        "default -- turn on when a run looks stuck and you want to confirm trajectories are "
        "still genuinely progressing.",
    )
    parser.add_argument(
        "--log-steps-file",
        default="particle_filtering_steps.log",
        help="only used when --log-steps is set -- file path per-step progress is written to.",
    )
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
        "--start-index",
        type=int,
        default=0,
        help="skip the first N problems in the pool before taking --num-problems -- e.g. "
        "--start-index 100 --num-problems 50 gets problems [100:150]. Useful to resume a "
        "run past a slice you already have results for, without redoing it.",
    )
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

    pf_cls = EntropicParticleFiltering if args.entropic else ParticleFiltering
    scaling_alg = pf_cls(sg, prm, resample_every=args.resample_every, log_steps=args.log_steps)

    problems = load_problems(args.dataset, args.num_problems, args.start_index)

    print(f"Policy:     {args.policy_model} @ {args.policy_endpoint}")
    prm_placement = args.prm_device if args.prm_backend == "hf" else "CUDA_VISIBLE_DEVICES"
    window_desc = f", windowed to last ~{args.prm_window_max_tokens} tokens" if args.prm_window_max_tokens > 0 else ""
    print(f"PRM:        {args.prm_model} ({args.prm_backend} backend) on {prm_placement}{window_desc}")
    print(f"Method:     {pf_cls.__name__}")
    print(f"Budget:     {args.budget} particles, max {args.max_steps} steps")
    print(f"Num chains: {args.num_chains}")
    print(f"Dataset:    {args.dataset} ({len(problems)} problems)")
    print("Marks:      v=correct  x=answered but wrong  o=no boxed answer (likely hit --max-steps)\n")

    sem = asyncio.Semaphore(args.concurrency)

    if args.out:
        # Fresh, empty file per run (mode="w", not append) -- same "overwrite on new run"
        # convention as --log-steps-file above. Truncating up front means every append below
        # can just open in "a" mode without re-deriving "is this the first write" logic.
        dirname = os.path.dirname(args.out)
        if dirname:
            os.makedirs(dirname, exist_ok=True)
        open(args.out, "w").close()
    out_lock = asyncio.Lock()

    async def _append_result(result: dict) -> None:
        # Written the moment each problem finishes, not batched into one jdump(results,
        # args.out) at the end -- a crash partway through (bad downstream code, a transient
        # policy/PRM error, OOM, etc.) used to mean every already-completed problem's
        # trajectory was lost right along with it, since nothing hit disk until the very last
        # line of main() ran (see run_particle_filtering_multi_gpu.py's matching fix/comment
        # for the exact failure this class of bug caused). Guarded by out_lock even though
        # asyncio's single-threaded cooperative scheduling already makes a plain synchronous
        # write here safe against interleaving from sibling run_one() calls (no `await` sits
        # between open and close) -- explicit is cheaper than relying on that invariant never
        # changing later.
        async with out_lock:
            with open(args.out, "a") as f:
                f.write(json.dumps(result) + "\n")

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
                result = {**row, "responses": responses, "chain_correct": [], "chain_has_answer": []}
            else:
                chain_correct = [is_correct(r, row["answer"]) for r in responses]
                chain_has_answer = [extract_boxed_answer(r) is not None for r in responses]
                # Per-chain marks so a wrong chain's cause is visible live, not just in the
                # final aggregate breakdown: "o" no boxed answer (forced to stop at
                # --max-steps before reaching one), "x" answered but wrong, "v" correct.
                marks = "".join(
                    "v" if c else ("x" if a else "o") for c, a in zip(chain_correct, chain_has_answer)
                )
                print(
                    f"[{idx + 1}/{len(problems)}] {row['uid']}: {sum(chain_correct)}/{len(chain_correct)} "
                    f"correct  [{marks}]"
                )
                result = {
                    **row,
                    "responses": responses,
                    "chain_correct": chain_correct,
                    "chain_has_answer": chain_has_answer,
                }
        if args.out:
            await _append_result(result)
        return result

    results = await asyncio.gather(*(run_one(i, row) for i, row in enumerate(problems)))

    print(format_accuracy(results, args.num_chains))

    if args.out:
        print(f"Wrote {len(results)} results (streamed incrementally as each finished) -> {args.out}")


if __name__ == "__main__":
    asyncio.run(main())
