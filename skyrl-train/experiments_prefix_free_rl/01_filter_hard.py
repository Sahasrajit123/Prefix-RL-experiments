"""
Stage 1  ->  D  (the set of HARD problems)

Paper: DAPO + OMNI-MATH levels 6-8, keep problems where pass@512 of the base model
is zero. 1k problems survive.

pass@512 on a large pool is brutally expensive, so we cascade:
    pass@8 -> pass@64 -> pass@512, only on survivors.
Cost is dominated by the first rung, which is the cheap one.

    python 01_filter_hard.py --pool 20000 --out $PREFIXRL_DATA/hard.jsonl
"""
import argparse, os
from datasets import load_dataset
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams
from common import POLICY_MODEL, DATA_ROOT, render_prompt, is_correct, jdump

CASCADE = [8, 64, 512]          # set to [8, 64] for a cheap first pass


def load_pool(n):
    ds = load_dataset("KbsdJames/Omni-MATH", split="test")
    ds = ds.filter(lambda r: r["difficulty"] is not None and r["difficulty"] >= 6)
    rows = [{"uid": f"omni-{i}", "question": r["problem"], "answer": r["answer"]}
            for i, r in enumerate(ds) if r["answer"]]
    return rows[:n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", type=int, default=20000)
    ap.add_argument("--tp", type=int, default=4)
    ap.add_argument("--max-tokens", type=int, default=16384)
    ap.add_argument("--out", default=os.path.join(DATA_ROOT, "hard.jsonl"))
    a = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(POLICY_MODEL)
    llm = LLM(POLICY_MODEL, tensor_parallel_size=a.tp, max_model_len=20480,
              gpu_memory_utilization=0.90)

    rows = load_pool(a.pool)
    total_samples = 0                     # <-- FLOPs accounting, keep it

    for k in CASCADE:
        if not rows:
            break
        sp = SamplingParams(n=k, temperature=0.6, top_p=0.95, max_tokens=a.max_tokens)
        prompts = [render_prompt(tok, r["question"]) for r in rows]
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
