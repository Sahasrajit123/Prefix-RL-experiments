"""
Phase 0  ->  THE GO/NO-GO EXPERIMENT.  Run this before touching SkyRL.

Reproduces Figure 4: accuracy of pi^0 conditioned on prefixes of increasing length.
The whole method rests on the *cliff* -- accuracy is ~0 until a key strategy-revealing
state is reached, then jumps sharply. If your (model, dataset, off-policy source) triple
has no cliff, prefixing buys nothing and no amount of SkyRL config will save you.

This also tells you empirically where to put the cut band. The paper's 40-80% is tuned
to their models; yours may want a different window.

    python 03_prefix_cliff.py --n-problems 100 --n-samples 32
"""
import argparse, os, json
import numpy as np
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams
from common import POLICY_MODEL, DATA_ROOT, render_policy_prompt, is_correct, jload

FRACS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--off", default=os.path.join(DATA_ROOT, "off.jsonl"))
    ap.add_argument("--n-problems", type=int, default=20)
    ap.add_argument("--n-samples", type=int, default=32)
    ap.add_argument("--tp", type=int, default=2)
    ap.add_argument("--out", default=os.path.join(DATA_ROOT, "cliff_diff_config_{datetime}.json"))
    ap.add_argument("--gpus", default=None,
                     help="comma-separated GPU ids to restrict to, e.g. '1,2,3,4' "
                          "(sets CUDA_VISIBLE_DEVICES before vLLM starts)")
    a = ap.parse_args()

    if a.gpus is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = a.gpus

    tok = AutoTokenizer.from_pretrained(POLICY_MODEL)
    llm = LLM(POLICY_MODEL, tensor_parallel_size=a.tp, max_model_len=32768,
              gpu_memory_utilization=0.90)

    probs = jload(a.off)[: a.n_problems]

    prompts, meta = [], []
    for r in probs:
        ids = tok.encode(r["trace"], add_special_tokens=False)
        for f in FRACS:
            h = int(f * len(ids))
            prefix = tok.decode(ids[:h]) if h else None
            prompts.append(render_policy_prompt(tok, r["question"], prefix))
            meta.append((r["uid"], f, prefix or "", r["answer"]))

    sp = SamplingParams(n=a.n_samples, temperature=1.0, top_p=1.0, max_tokens=16384) ###temporary change from 0.6 and 0.95
    outs = llm.generate(prompts, sp)

    acc = {}
    for (uid, f, prefix, ans), o in zip(meta, outs):
        # verify on the FULL transcript: prefix + completion
        hits = sum(is_correct(prefix + c.text, ans) for c in o.outputs)
        acc.setdefault(uid, {})[f] = hits / a.n_samples

    with open(a.out, "w") as fh:
        json.dump(acc, fh, indent=2)

    print("\nfrac  " + "  ".join(f"{f:.1f}" for f in FRACS))
    for uid, d in acc.items():
        print(f"{uid[:12]:12s} " + "  ".join(f"{d[f]:.2f}" for f in FRACS))
    mean = [np.mean([d[f] for d in acc.values()]) for f in FRACS]
    print("MEAN         " + "  ".join(f"{m:.2f}" for m in mean))
    print("\nLook for: ~0 at frac=0 (these are hard problems, by construction),")
    print("then a sharp jump somewhere in the middle. That jump IS the method.")


if __name__ == "__main__":
    main()
