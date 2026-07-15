"""
Stage 4  ->  SkyRL parquet.

Per original problem x we emit:
    1 no-prefix row   : prompt = x
    3 prefixed rows   : prompt = concat(x, y_off[:h]),  h ~ Uniform(40%, 80%) of trace TOKENS
-> the paper's 3:1 mixture.

Reward for a prefixed row is IDENTICAL to its no-prefix counterpart (same ground truth).

Ablation switches:
    --mode mixed      3:1  (main PrefixRL run)
    --mode prefix     prefixed rows only  (back-generalization experiment, Fig 5)
    --mode noprefix   no-prefix only      (on-policy RL baseline)

ANSWER-LEAK GUARD (required for a non-thinking prefix source -- see common.leaks_answer()):
the sampled cut fraction backs off by 10% at a time while leaks_answer(prefix) is True. If it
still leaks after backing off to (approximately) the start of the trace, the whole trace is
answer-dominated -- that (problem, repetition) is skipped rather than emitted with a leaked
answer. Do not remove or weaken this; verify it post-hoc with the sanity check in TASK.md.
"""
import argparse, os, random
import pandas as pd
from transformers import AutoTokenizer
from common import (POLICY_MODEL, DATA_ROOT, build_messages, jload, leaks_answer,
                    assert_no_truncation, PREFIX_FRAC_LO, PREFIX_FRAC_HI, N_PREFIXES_PER_PROBLEM)

CUT_BACKOFF_STEP = 0.10


def _pick_safe_prefix(ids, tok, f, rng):
    """Starting at fraction `f`, back off by CUT_BACKOFF_STEP while the resulting prefix
    leaks the final answer (see common.leaks_answer()). Returns (prefix_text, n_tokens, frac)
    on success, or None if the trace is answer-dominated even near its start."""
    while f > 0:
        h = max(1, int(f * len(ids)))
        candidate = tok.decode(ids[:h])
        if not leaks_answer(candidate):
            return candidate, h, f
        f -= CUT_BACKOFF_STEP
    return None


def rows_for(r, tok, mode, rng):
    ids = tok.encode(r["trace"], add_special_tokens=False)
    out = []
    skipped_leaked = 0

    if mode in ("mixed", "noprefix"):
        out.append(dict(uid=f'{r["uid"]}::np', orig_uid=r["uid"], prefix_frac=0.0,
                        prefix_text="", prefix_n_tokens=0,
                        messages=build_messages(r["question"]),
                        answer=r["answer"], question=r["question"]))

    if mode in ("mixed", "prefix"):
        for j in range(N_PREFIXES_PER_PROBLEM):
            f0 = rng.uniform(PREFIX_FRAC_LO, PREFIX_FRAC_HI)
            picked = _pick_safe_prefix(ids, tok, f0, rng)
            if picked is None:
                skipped_leaked += 1
                continue          # whole trace is answer-dominated -- skip this repetition
            ptxt, h, f = picked
            out.append(dict(uid=f'{r["uid"]}::p{j}', orig_uid=r["uid"], prefix_frac=f,
                            prefix_text=ptxt, prefix_n_tokens=h,
                            messages=build_messages(r["question"], ptxt),
                            answer=r["answer"], question=r["question"]))
    return out, skipped_leaked


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--off", default=os.path.join(DATA_ROOT, "off.jsonl"))
    ap.add_argument("--mode", choices=["mixed", "prefix", "noprefix"], default="mixed")
    ap.add_argument("--val-frac", type=float, default=0.3)
    ap.add_argument("--outdir", default=DATA_ROOT)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    rng = random.Random(a.seed)
    tok = AutoTokenizer.from_pretrained(POLICY_MODEL)
    off = jload(a.off)
    rng.shuffle(off)

    n_val = int(a.val_frac * len(off))
    val_src, train_src = off[:n_val], off[n_val:]

    def to_df(src, mode):
        recs = []
        total_skipped = 0
        for r in src:
            rows, skipped = rows_for(r, tok, mode, rng)
            total_skipped += skipped
            for row in rows:
                recs.append({
                    "data_source": "prefix_math",
                    "prompt": row["messages"],
                    "env_class": "prefix_math",
                    "reward_spec": {"method": "rule", "ground_truth": row["answer"]},
                    "extra_info": {
                        "uid": row["uid"],
                        "orig_uid": row["orig_uid"],
                        "prefix_frac": row["prefix_frac"],
                        "prefix_text": row["prefix_text"],
                        "prefix_n_tokens": row["prefix_n_tokens"],
                        "has_prefix": row["prefix_n_tokens"] > 0,
                    },
                })
        return pd.DataFrame(recs), total_skipped

    tr, tr_skipped = to_df(train_src, a.mode)
    # VALIDATION IS ALWAYS NO-PREFIX. Every number in the paper is reported on the
    # original problems. Do not let prefixed rows leak into eval.
    va, va_skipped = to_df(val_src, "noprefix")

    # Loud failure now beats a silent no-op later: if the longest prefix would get
    # left-truncated by generator.max_input_length, the strategy-revealing state gets cut off
    # and the whole method silently becomes a no-op. Check BEFORE writing anything.
    assert_no_truncation(tr["extra_info"].apply(lambda e: e["prefix_n_tokens"]).tolist())

    os.makedirs(a.outdir, exist_ok=True)
    tr.to_parquet(os.path.join(a.outdir, f"train_{a.mode}.parquet"))
    va.to_parquet(os.path.join(a.outdir, "validation.parquet"))

    if tr_skipped:
        print(f"WARNING: skipped {tr_skipped} prefix repetitions -- answer-dominated even "
              f"near the start of the trace (leaks_answer() never cleared). This shrinks the "
              f"3:1 mixture slightly; report this count, don't silently ignore it.")
    npre = int(tr["extra_info"].apply(lambda e: e["has_prefix"]).sum())
    print(f"train[{a.mode}] = {len(tr)} rows ({npre} prefixed / {len(tr)-npre} no-prefix)")
    print(f"val = {len(va)} rows (no-prefix only)")


if __name__ == "__main__":
    main()
