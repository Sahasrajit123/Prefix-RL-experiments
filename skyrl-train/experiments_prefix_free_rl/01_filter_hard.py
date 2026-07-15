"""
Stage 1  ->  D  (the set of HARD problems)

PHASE A (scale-up): lighteval/MATH-Hard's TRAIN split, keep problems where the POLICY
(Qwen2.5-1.5B-Instruct, small + non-thinking) has pass@k == 0.

NOTE: "lighteval/MATH" (no suffix) does not exist on the Hub -- verified by actually trying
to load it, not assumed. The real dataset is lighteval/MATH-Hard, config "default". Its train
split turns out to be ALL 2304 rows at level 5 already (verified: Counter(level) == all
"Level 5") -- no level filter needed, and ~17x more level-5 problems than
HuggingFaceH4/MATH-500's test split (134). The original MATH-500-based version of this script
is kept commented out below for reference.

TWO schema differences from MATH-500, both verified by loading the dataset directly:
  - `level` is the STRING "Level 5", not an int 5.
  - There is NO `answer` field at all. The ground truth lives only inside `solution`'s
    trailing \\boxed{...} -- extracted here via common.extract_boxed_answer(). Verified all
    2304 rows have a \\boxed{} in `solution` (zero missing).

pass@512 on a large pool is brutally expensive, so we cascade:
    pass@8 -> pass@64 -> pass@512, only on survivors.
Cost is dominated by the first rung, which is the cheap one. Note the pool is now ~17x bigger
than the MATH-500 version, so first-rung cost scales accordingly -- lower --pool if that's
too expensive for a first pass.

    python 01_filter_hard.py --pool 1000 --out $PREFIXRL_DATA/hard.jsonl
"""
import argparse, os
from datasets import load_dataset
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams
from common import POLICY_MODEL, DATA_ROOT, render_sampling_prompt, is_correct, jdump, extract_boxed_answer

CASCADE = [8, 64] ##, 512]          # set to [8, 64] for a cheap first pass


def load_pool(n):
    ds = load_dataset("lighteval/MATH-Hard", "default", split="train")
    ds = ds.filter(lambda r: r["level"] == "Level 5")   # defensive; verified already all Level 5
    rows = []
    for i, r in enumerate(ds):
        ans = extract_boxed_answer(r["solution"])
        if ans:
            rows.append({"uid": f"mathhard-{i}", "question": r["problem"], "answer": ans})
    return rows[:n]


# --- previous (MATH-500) version, kept for reference -- do not silently switch back ---
# def load_pool(n):
#     ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
#     ds = ds.filter(lambda r: r["level"] == 5)
#     rows = [{"uid": r["unique_id"], "question": r["problem"], "answer": r["answer"]}
#             for r in ds if r["answer"]]
#     return rows[:n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", type=int, default=1000)  # lighteval/MATH-Hard train has 2304 rows
    ap.add_argument("--tp", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=16384)
    ap.add_argument("--out", default=os.path.join(DATA_ROOT, "hard.jsonl"))
    ap.add_argument("--gpus", default=None,
                     help="comma-separated GPU ids to restrict to, e.g. '1,2,3,4' "
                          "(sets CUDA_VISIBLE_DEVICES before vLLM starts)")
    a = ap.parse_args()

    if a.gpus is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = a.gpus

    tok = AutoTokenizer.from_pretrained(POLICY_MODEL)
    llm = LLM(POLICY_MODEL, tensor_parallel_size=a.tp, max_model_len=20480,
              gpu_memory_utilization=0.90)

    rows = load_pool(a.pool)
    total_samples = 0                     # <-- FLOPs accounting, keep it

    for k in CASCADE:
        if not rows:
            break
        sp = SamplingParams(n=k, temperature=0.6, top_p=0.95, max_tokens=a.max_tokens)
        prompts = [render_sampling_prompt(tok, r["question"]) for r in rows]
        outs = llm.generate(prompts, sp)

        survivors = []
        for r, o in zip(rows, outs):
            total_samples += k
            solved = any(is_correct(c.text, r["answer"]) for c in o.outputs)
            if not solved:
                survivors.append(r)
        print(f"[pass@{k}] {len(rows)} -> {len(survivors)} unsolved "
              f"({100*len(survivors)/max(1,len(rows)):.1f}%)")
        rows = survivors

    for r in rows:
        r["hard_at"] = CASCADE[-1]
    jdump(rows, a.out)
    print(f"D = {len(rows)} hard problems -> {a.out}")
    print(f"FILTER_SAMPLES_DRAWN={total_samples}   # log this for the FLOPs axis")


if __name__ == "__main__":
    main()
