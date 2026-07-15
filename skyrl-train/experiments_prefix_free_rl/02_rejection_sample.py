"""
Stage 2  ->  D_off  (one CORRECT trace per hard problem)

Note the tension baked into the paper's setup: D is *defined* as pass@k == 0 under pi^0
(pass@64 in THIS repo's cascade, not the paper's pass@512 -- see 01_filter_hard.py's
CASCADE), so rejection-sampling pi^0 for a correct trace is by construction near-hopeless
for exactly those problems. The paper resolves this at pass@512 scale by spending an
enormous rejection budget (and eats the cost honestly in the FLOPs-matched plots).

Cheaper + validated by the paper (Sec 5.1, Fig 12): source prefixes from a DIFFERENT,
STRONGER model. PHASE A: Qwen2.5-Math-7B-Instruct (in-family, non-thinking) prefixes on the
Qwen2.5-1.5B-Instruct policy. Set OFFPOLICY_MODEL in common.py.

CONTEXT LENGTH: Qwen2.5-Math-7B-Instruct's config.json reports max_position_embeddings=4096
with NO rope_scaling entry -- verified by pulling the actual config, not assumed. That's a
genuine hard limit on this checkpoint (it's a shorter-context math specialist, unlike general
Qwen2.5-Instruct's 32K), not vLLM being overly cautious -- forcing past it via
VLLM_ALLOW_LONG_MAX_MODEL_LEN would risk NaNs (no RoPE scaling to fall back on). max_model_len
and SamplingParams.max_tokens below are sized to fit inside that ceiling; prompts here are
short (verified: max ~900 tokens over 200 sampled problems), so there's still ~3000 tokens of
generation budget per attempt.

    python 02_rejection_sample.py --budget 64 --out $PREFIXRL_DATA/off.jsonl
"""
import argparse, os
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams
from common import OFFPOLICY_MODEL, DATA_ROOT, render_sampling_prompt, is_correct, jdump, jload


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hard", default=os.path.join(DATA_ROOT, "hard.jsonl"))
    ap.add_argument("--budget", type=int, default=64, help="max attempts per problem")
    ap.add_argument("--round", type=int, default=16, help="samples per round")
    ap.add_argument("--tp", type=int, default=4)
    ap.add_argument("--out", default=os.path.join(DATA_ROOT, "off.jsonl"))
    ap.add_argument("--max-tokens", type=int, default=16384)
    ap.add_argument("--gpus", default=None,
                     help="comma-separated GPU ids to restrict to, e.g. '1,2,3,4' "
                          "(sets CUDA_VISIBLE_DEVICES before vLLM starts)")
    a = ap.parse_args()

    if a.gpus is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = a.gpus

    tok = AutoTokenizer.from_pretrained(OFFPOLICY_MODEL)
    llm = LLM(OFFPOLICY_MODEL, tensor_parallel_size=a.tp, max_model_len=4096,
              gpu_memory_utilization=0.90)

    todo = jload(a.hard)
    found, drawn = {}, 0

    spent = 0
    while todo and spent < a.budget:
        k = min(a.round, a.budget - spent)
        sp = SamplingParams(n=k, temperature=0.8, top_p=0.95, max_tokens=a.max_tokens)
        outs = llm.generate([render_sampling_prompt(tok, r["question"]) for r in todo], sp)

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
