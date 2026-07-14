# PrefixRL — Llama-8B replication

Reproduction of *Reuse your FLOPs: Scaling RL on Hard Problems by Conditioning on Very
Off-Policy Prefixes* (Setlur, Wang, Cohen, Rashidinejad, Xie — FAIR, arXiv 2601.18795)
on SkyRL.

## Model substitution

The paper's `pi^0` is Llama-3.1-8B-Instruct **distilled on OpenThoughtsV3** — Llama-3.1-8B
is not a thinking model, so they add a distillation stage. No public checkpoint matches
this (the OpenThinker3 releases are Qwen2.5-based), and reproducing it means SFT on
OpenThoughts3-1.2M.

We substitute **`deepseek-ai/DeepSeek-R1-Distill-Llama-8B`**: same Llama-3.1-8B backbone,
already a long-CoT thinking model, still weak enough on olympiad math that
`pass@512 ≈ 0` holds on plenty of OMNI-MATH L6–8. Nothing in the paper's claims depends on
the distillation recipe. Swap `POLICY_MODEL` in `scripts/common.py` if you later run the
real OpenThoughts distill.

Off-policy source defaults to `Qwen/Qwen3-4B` (cross-family). The paper validates this
explicitly — Qwen3 prefixes on a Llama policy work as well as same-family ones — and it is
much cheaper, because the whole point of `D` is that `pi^0` almost never solves it.

## Run order

```bash
export PREFIXRL_DATA=$HOME/data/prefixrl

# 0. VERIFY THE PROMPT TEMPLATE. 30 seconds. Do not skip.
python skyrl/prompt_patch.py --selftest

# 1. hard-problem filter  -> D
python scripts/01_filter_hard.py --pool 20000 --tp 4

# 2. rejection sampling   -> D_off
python scripts/02_rejection_sample.py --budget 64 --tp 4

# 3. GO/NO-GO: the accuracy-vs-prefix-length cliff (Fig 4)
python scripts/03_prefix_cliff.py --n-problems 20 --n-samples 32

# 4. build parquets
python scripts/04_build_dataset.py --mode mixed
python scripts/04_build_dataset.py --mode noprefix   # baseline
python scripts/04_build_dataset.py --mode prefix     # back-generalization ablation

# 5. train
MODE=mixed    bash configs/run_prefixrl.sh
MODE=noprefix bash configs/run_prefixrl.sh
```

Register the env first: copy `skyrl/prefix_math_env.py` to
`skyrl_gym/envs/prefix_math/env.py` and add it to `skyrl_gym/envs/__init__.py`.
Then apply the tokenization patch described in `skyrl/prompt_patch.py`.

## What to watch, in priority order

1. **`all_negative_ratio` on no-prefix prompts.** Fastest signal the method is working.
   PrefixRL should push this well below the on-policy baseline. If it doesn't, stop and
   go back to step 3.
2. **Token entropy.** Should stay roughly flat. (Contrast: SFT+RL collapses it to ~0.01.)
3. **Back-generalization.** Train with `MODE=prefix`, eval on no-prefix. If no-prefix
   accuracy rises despite never being trained on, you've reproduced the paper's most
   interesting claim — and it's the cheapest one to get.
4. Compute-matched training accuracy, with the rejection-sampling cost drawn as a shaded
   offset. Log `FILTER_SAMPLES_DRAWN` and `REJECTION_SAMPLES_DRAWN` from steps 1–2.
5. Held-out pass@k on AIME'25 / HMMT'25.

## Not yet built

- SFT+RL baseline (the paper's *strongest* baseline — you need it for the headline claim)
- Importance-weighted off-policy RL and LUFFY baselines (only needed for the
  training-dynamics section; skip for v1)
- `math_verify` swap-in for the crude normalizer in `common.py` — do this before any run
  you intend to report. Mis-scoring silently poisons `D_off`.
