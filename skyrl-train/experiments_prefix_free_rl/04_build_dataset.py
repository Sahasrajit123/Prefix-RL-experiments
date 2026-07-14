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
"""
import argparse, os, random
import pandas as pd
from transformers import AutoTokenizer
from common import (POLICY_MODEL, DATA_ROOT, build_messages, jload,
                    PREFIX_FRAC_LO, PREFIX_FRAC_HI, N_PREFIXES_PER_PROBLEM)


def rows_for(r, tok, mode, rng):
    ids = tok.encode(r["trace"], add_special_tokens=False)
    out = []

    if mode in ("mixed", "noprefix"):
        out.append(dict(uid=f'{r["uid"]}::np', orig_uid=r["uid"], prefix_frac=0.0,
                        prefix_text="", prefix_n_tokens=0,
                        messages=build_messages(r["question"]),
                        answer=r["answer"], question=r["question"]))

    if mode in ("mixed", "prefix"):
        for j in range(N_PREFIXES_PER_PROBLEM):
            f = rng.uniform(PREFIX_FRAC_LO, PREFIX_FRAC_HI)
            h = max(1, int(f * len(ids)))
            ptxt = tok.decode(ids[:h])
            out.append(dict(uid=f'{r["uid"]}::p{j}', orig_uid=r["uid"], prefix_frac=f,
                            prefix_text=ptxt, prefix_n_tokens=h,
                            messages=build_messages(r["question"], ptxt),
                            answer=r["answer"], question=r["question"]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--off", default=os.path.join(DATA_ROOT, "off.jsonl"))
    ap.add_argument("--mode", choices=["mixed", "prefix", "noprefix"], default="mixed")
    ap.add_argument("--val-frac", type=float, default=0.1)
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
        for r in src:
            for row in rows_for(r, tok, mode, rng):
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
        return pd.DataFrame(recs)

    tr = to_df(train_src, a.mode)
    # VALIDATION IS ALWAYS NO-PREFIX. Every number in the paper is reported on the
    # original problems. Do not let prefixed rows leak into eval.
    va = to_df(val_src, "noprefix")

    os.makedirs(a.outdir, exist_ok=True)
    tr.to_parquet(os.path.join(a.outdir, f"train_{a.mode}.parquet"))
    va.to_parquet(os.path.join(a.outdir, "validation.parquet"))

    npre = int(tr["extra_info"].apply(lambda e: e["has_prefix"]).sum())
    print(f"train[{a.mode}] = {len(tr)} rows ({npre} prefixed / {len(tr)-npre} no-prefix)")
    print(f"val = {len(va)} rows (no-prefix only)")


if __name__ == "__main__":
    main()
