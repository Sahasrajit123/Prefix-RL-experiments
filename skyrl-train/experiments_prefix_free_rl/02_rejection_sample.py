"""
Stage 2  ->  D_off  (one CORRECT trace per hard problem)

Note the tension baked into the paper's setup: D is *defined* as pass@512 == 0 under
pi^0, so rejection-sampling pi^0 for a correct trace is by construction near-hopeless
for exactly those problems. The paper resolves this by spending an enormous rejection
budget (and eats the cost honestly in the FLOPs-matched plots).

Cheaper + validated by the paper (Sec 5.1, Fig 12): source prefixes from a DIFFERENT,
STRONGER model. Qwen3-4B prefixes on a Llama policy give the same gains. Set
OFFPOLICY_MODEL in common.py.

    python 02_rejection_sample.py --budget 64 --out $PREFIXRL_DATA/off.jsonl
"""
import argparse, os
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams
from common import OFFPOLICY_MODEL, DATA_ROOT, render_prompt, is_correct, jdump, jload


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hard", default=os.path.join(DATA_ROOT, "hard.jsonl"))
    ap.add_argument("--budget", type=int, default=64, help="max attempts per problem")
    ap.add_argument("--round", type=int, default=16, help="samples per round")
    ap.add_argument("--tp", type=int, default=4)
    ap.add_argument("--out", default=os.path.join(DATA_ROOT, "off.jsonl"))
    a = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(OFFPOLICY_MODEL)
    llm = LLM(OFFPOLICY_MODEL, tensor_parallel_size=a.tp, max_model_len=24576,
              gpu_memory_utilization=0.90)

    todo = jload(a.hard)
    found, drawn = {}, 0

    spent = 0
    while todo and spent < a.budget:
        k = min(a.round, a.budget - spent)
        sp = SamplingParams(n=k, temperature=0.8, top_p=0.95, max_tokens=20480)
        outs = llm.generate([render_prompt(tok, r["question"]) for r in todo], sp)

        still = []
        for r, o in zip(todo, outs):
            drawn += k
            hit = next((c.text for c in o.outputs if is_correct(c.text, r["answer"])), None)
            if hit is not None:
                # store the trace WITHOUT the <think> wrapper -- we re-add it at prompt time
                trace = hit.split("</think>")[0].replace("<think>", "").strip() \
                        if "</think>" in hit else hit.strip()
                found[r["uid"]] = {**r, "trace": trace, "source_model": OFFPOLICY_MODEL,
                                   "attempts_to_hit": spent + k}
            else:
                still.append(r)
        spent += k
        todo = still
        print(f"[budget {spent}/{a.budget}] solved {len(found)}, remaining {len(todo)}")

    jdump(list(found.values()), a.out)
    print(f"D_off = {len(found)} traces -> {a.out}")
    print(f"REJECTION_SAMPLES_DRAWN={drawn}   # goes into the shaded FLOPs offset")


if __name__ == "__main__":
    main()
