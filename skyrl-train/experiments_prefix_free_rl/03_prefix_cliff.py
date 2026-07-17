"""
Phase 0  ->  THE GO/NO-GO EXPERIMENT.  Run this before touching SkyRL.

Reproduces Figure 4: accuracy of pi^0 conditioned on prefixes of increasing length.
The whole method rests on the *cliff* -- accuracy is ~0 until a key strategy-revealing
state is reached, then jumps sharply. If your (model, dataset, off-policy source) triple
has no cliff, prefixing buys nothing and no amount of SkyRL config will save you.

This also tells you empirically where to put the cut band. The paper's 40-80% is tuned
to their models; yours may want a different window.

    python 03_prefix_cliff.py --n-problems 100 --n-samples 32

--responses-file mode (added for the particle-filtering side of the repo): instead of
sweeping FRACS over an --off pool's `trace` field, use a probabilistic_inference_scaling
results_*.jsonl file's FULL `response` text (see run_particle_filtering.py --out) verbatim
as a single prefix -- no fractional slicing -- and check whether the policy can complete it
correctly. Most PF trajectories at a small --max-steps never reach \\boxed{} at all (cut off
mid-reasoning); this mode still hands over the raw, possibly-incomplete text as-is and asks
the policy to finish it, same as any other prefix here:

    python 03_prefix_cliff.py --responses-file results_max_step_15_first_300.jsonl \\
        --n-samples 32
"""
import argparse, os, json, time
import numpy as np
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams
from common import POLICY_MODEL, DATA_ROOT, render_policy_prompt, is_correct, jload

FRACS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


def run_from_responses(tok, llm, a):
    """--responses-file mode. Each row's response(s) (list, since a PF run's --num-chains can
    be >1 -- most files have exactly one) become the prefix verbatim, whether or not it
    reached \\boxed{} -- no FRACS slicing, a single condition per response, since there's
    nothing left to fractionally vary once the whole thing is already given. Grading matches
    the FRACS branch's own convention exactly (is_correct(prefix + completion, answer), a
    plain hit/miss -- a missing or wrong boxed answer both just fail this check, no separate
    "no boxed answer" bucket), not run_particle_filtering.py's v/x/o breakdown."""
    rows = jload(a.responses_file)[: a.n_problems]

    prompts, meta = [], []
    for r in rows:
        responses = r["responses"]
        for i, response in enumerate(responses):
            label = r["uid"] if len(responses) == 1 else f"{r['uid']}#{i}"
            prompts.append(render_policy_prompt(tok, r["question"], response))
            meta.append((label, response, r["answer"]))

    sp = SamplingParams(n=a.n_samples, temperature=1.0, top_p=1.0, max_tokens=16384)
    outs = llm.generate(prompts, sp)

    acc = {}
    for (label, prefix, ans), o in zip(meta, outs):
        hits = sum(is_correct(prefix + c.text, ans) for c in o.outputs)
        acc[label] = hits / a.n_samples

    out_path = a.out
    if out_path is None:
        base, _ = os.path.splitext(a.responses_file)
        out_path = f"{base}_continued_{int(time.time())}.json"
    with open(out_path, "w") as fh:
        json.dump(acc, fh, indent=2)

    print(f"\n{'uid':14s} acc")
    for label, v in acc.items():
        print(f"{label[:14]:14s} {v:.2f}")
    print(f"MEAN           {np.mean(list(acc.values())):.2f}")
    print(f"\nWrote {len(acc)} results -> {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--off", default=os.path.join(DATA_ROOT, "off.jsonl"))
    ap.add_argument(
        "--responses-file",
        default=None,
        help="path to a probabilistic_inference_scaling results_*.jsonl file "
        "({uid, question, answer, responses}) -- switches to the FULL-response-as-prefix "
        "mode described in the module docstring instead of the --off + FRACS sweep.",
    )
    ap.add_argument("--n-problems", type=int, default=20)
    ap.add_argument("--n-samples", type=int, default=32)
    ap.add_argument("--tp", type=int, default=2)
    ap.add_argument(
        "--out",
        default=None,
        help="defaults to cliff_diff_config_<timestamp>.json under DATA_ROOT (FRACS mode) "
        "or <responses-file>_continued_<timestamp>.json next to the input (--responses-file "
        "mode).",
    )
    ap.add_argument("--gpus", default=None,
                     help="comma-separated GPU ids to restrict to, e.g. '1,2,3,4' "
                          "(sets CUDA_VISIBLE_DEVICES before vLLM starts)")
    a = ap.parse_args()

    if a.gpus is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = a.gpus

    tok = AutoTokenizer.from_pretrained(POLICY_MODEL)
    llm = LLM(POLICY_MODEL, tensor_parallel_size=a.tp, max_model_len=32768,
              gpu_memory_utilization=0.90)

    if a.responses_file:
        run_from_responses(tok, llm, a)
        return

    if a.out is None:
        a.out = os.path.join(DATA_ROOT, f"cliff_diff_config_{int(time.time())}.json")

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
