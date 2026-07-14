# TASK: Stand up a PrefixRL replication on SkyRL

You are setting up and validating a research pipeline. Work through the phases **in order**
and **stop at the first failure** — several later stages fail silently rather than loudly,
so an unverified earlier stage is worse than useless.

Paper: *Reuse your FLOPs: Scaling RL on Hard Problems by Conditioning on Very Off-Policy
Prefixes* (Setlur, Wang, Cohen, Rashidinejad, Xie — FAIR, arXiv 2601.18795).

## The one-sentence summary of the method

PrefixRL is **a data change, not an algorithm change**. Training is vanilla GRPO. The only
difference from ordinary RL is that ~75% of prompts are `concat(x, y_off[:h])` — the problem
plus a truncated *correct solution trace from a different model* — with the reward identical
to the no-prefix version of the same problem. Gradient masking on the prefix is free, because
the prefix lives in the *prompt* and prompt tokens are never in the loss mask.

**If you find yourself subclassing the trainer or writing an advantage estimator, you have
taken a wrong turn.** The only framework code you should touch is (a) a new gym env and
(b) one tokenization patch.

## Hardware — read this before you copy any command from any doc

The nodes are named `skampere{1,2,3}`. **They are not Ampere.** They are 8× **B200**
(Blackwell, sm_100, 180GB each). Node names are not claims about hardware.

Consequences, all non-negotiable:
- **torch ≥ 2.7, CUDA ≥ 12.8.** Older builds have no sm_100 kernels.
- **bf16 only.** No FP8.
- **No FlashAttention-3** — it is Hopper-only. vLLM should select FlashInfer or a
  Blackwell-capable FA build.
- **Ignore SkyRL's legacy `vllm==0.9.2` / `Dockerfile.ray244` path entirely.** It will not
  work here.

The failure mode that matters: a stale torch on Blackwell does **not** error out. It silently
falls back to slow kernels. You discover this four days into a generation job. Hence Phase 0.

---

## Phase 0 — Preflight (do not skip, do not reorder)

```bash
python scripts/00_preflight.py          # add --full to also load the model in vLLM
python skyrl/prompt_patch.py --selftest
```

Both must pass. `00_preflight.py` asserts python 3.12, sm_100, torch/CUDA floors, ray version
(NOT 2.47.0/2.47.1 — known uv+ray bugs), libnuma presence, and that a bf16 matmul actually
executes rather than merely reporting a version string.

`prompt_patch.py --selftest` is described below and is the highest-value 30 seconds in the
project.

Also check what the cluster already provides before resolving torch from scratch:

```bash
module avail python; module avail cuda
```

If there's a curated torch 2.7+/cu128 module, building on it may be less painful than letting
uv resolve everything.

---

## Phase 1 — Environment

```bash
# Keep EVERYTHING off AFS. uv symlink farms + Ray working-dir copies + AFS = pain.
export SCRATCH=/scratch/$USER
export UV_CACHE_DIR=$SCRATCH/.uv-cache
export UV_PYTHON_INSTALL_DIR=$SCRATCH/.uv-python
export HF_HOME=$SCRATCH/hf
export TMPDIR=$SCRATCH/tmp
export PREFIXRL_DATA=$SCRATCH/data/prefixrl
mkdir -p $UV_CACHE_DIR $UV_PYTHON_INSTALL_DIR $HF_HOME $TMPDIR $PREFIXRL_DATA

# uv — avoid versions 0.8.0/0.8.1/0.8.2 (broken `--with` flag)
uv --version
uv python list                      # inspect what's available
uv python install 3.12              # SkyRL REQUIRES 3.12. Not 3.13 (wheel resolution breaks).

# SkyRL. Use the NEWEST tag — you need Blackwell-compatible pins.
git clone https://github.com/NovaSky-AI/SkyRL.git $SCRATCH/SkyRL
cd $SCRATCH/SkyRL
git tag -l | tail                   # pick the newest skyrl_train-* tag; report which
git checkout <newest-tag>

# Base venv OUTSIDE the package dir — Ray ships the working directory to every worker,
# and a venv inside it gets copied.
uv venv --python 3.12 --seed ~/venvs/skyrl
source ~/venvs/skyrl/bin/activate
cd $SCRATCH/SkyRL/skyrl-train
uv sync --active --extra vllm
uv pip install wandb math-verify

# The Ray/uv hook. Without it, uv-managed deps never reach Ray workers.
export RAY_RUNTIME_ENV_HOOK=ray._private.runtime_env.uv_runtime_env_hook.hook

# Shared box: stale Ray heads from other users on the default port are a classic hour-waster.
ray start --head --temp-dir=$SCRATCH/ray --port=6479 --dashboard-port=8266
```

**libnuma.** If `00_preflight.py` flags it missing (likely — no sudo on these boxes), build
to a local prefix:

```bash
wget https://github.com/numactl/numactl/releases/download/v2.0.16/numactl-2.0.16.tar.gz
tar xzf numactl-2.0.16.tar.gz && cd numactl-2.0.16
./configure --prefix=$LFS_HOME/.local && make && make install
export CPATH=$LFS_HOME/.local/include:$CPATH
export LIBRARY_PATH=$LFS_HOME/.local/lib:$LIBRARY_PATH
export LD_LIBRARY_PATH=$LFS_HOME/.local/lib:$LD_LIBRARY_PATH
```

Otherwise it surfaces much later as
`undefined symbol: numa_parse_nodestring` inside a Ray worker.

**Sanity check the install with SkyRL's own GSM8K quickstart on a 1.5B model before touching
any PrefixRL code.** If that doesn't train, the problem is the install, not the method — and
you want to know now, not while debugging a prefix bug that isn't there.

---

## Phase 2 — Wire in the PrefixRL code

The nine files in this repo are already written. Two integration points:

**(a) The gym env.**
```bash
mkdir -p skyrl-gym/skyrl_gym/envs/prefix_math
cp skyrl/prefix_math_env.py skyrl-gym/skyrl_gym/envs/prefix_math/env.py
# then add to skyrl_gym/envs/__init__.py:
#   register(id="prefix_math", entry_point="skyrl_gym.envs.prefix_math.env:PrefixMathEnv")
```
Its one non-default behavior: it verifies `prefix_text + completion`, not the completion
alone. With 40–80% cuts the `\boxed{}` is almost always in the completion, but when a cut
lands late in a trace where the model already committed, scoring the completion alone
silently returns 0 and poisons the advantages.

**(b) THE TOKENIZATION PATCH — the thing most likely to sink this project.**

The prefix is a *partial assistant turn*, not a user message. SkyRL's dataset does
`apply_chat_template(messages, add_generation_prompt=True)`. Handed a row that ends in an
assistant message, that appends an end-of-turn token and opens a **new** assistant turn — so
the model reads the prefix as a *finished answer* and starts over.

Training will run. Loss will decrease. Rewards will be quietly terrible. You will spend a week
blaming the advantage estimator.

The fix is HF's `continue_final_message=True`, which renders the final assistant message
without its terminator. Find the seam:

```bash
grep -rn "apply_chat_template" skyrl-train/skyrl_train/
```

and route it through `render()` in `skyrl/prompt_patch.py`. **The exact file moves between
SkyRL releases, which is why it is not hardcoded.** Report where you found it.

Then:
```bash
python skyrl/prompt_patch.py --selftest
```
This prints the rendered prefixed prompt and asserts it (i) ends mid-sentence with no closing
turn token and (ii) contains exactly one `<think>` tag. **Read the printed prompt with your own
eyes.** Do not proceed on a green checkmark alone.

---

## Phase 3 — Data pipeline

```bash
python scripts/01_filter_hard.py --pool 20000 --tp 8   # -> D:     hard problems (pass@k == 0)
python scripts/02_rejection_sample.py --budget 64      # -> D_off: one correct trace each
python scripts/03_prefix_cliff.py --n-problems 20 --n-samples 32
```

### `03_prefix_cliff.py` IS THE GO/NO-GO. Run it before touching the trainer.

It reproduces the paper's Figure 4: accuracy conditioned on prefixes of increasing length.
The entire method rests on a **cliff** — accuracy near zero until a strategy-revealing state
is reached, then a sharp jump. **If your (model, dataset, prefix-source) triple has no cliff,
prefixing buys nothing and no trainer config will save it.** It also tells you empirically
whether the paper's 40–80% cut band is right for *your* models rather than theirs.

Report the mean accuracy-vs-fraction curve. Do not proceed to Phase 4 without discussing it.

Then:
```bash
python scripts/04_build_dataset.py --mode mixed      # PrefixRL: 3:1 prefixed:no-prefix
python scripts/04_build_dataset.py --mode noprefix   # on-policy RL baseline
python scripts/04_build_dataset.py --mode prefix     # back-generalization ablation
```

**Add this assert to `04_build_dataset.py`** before it writes anything:
```python
assert tr["extra_info"].apply(lambda e: e["prefix_n_tokens"]).max() + 512 < MAX_INPUT_LENGTH, \
    "prefixes will be truncated -- the method becomes a no-op"
```
Left-truncating a prefix destroys the strategy-revealing state. With 180GB/GPU there is no
excuse for it; `max_input_length` is set to 32768.

**Swap the crude answer normalizer in `common.py` for `math-verify` before any run you intend
to report.** Symbolic equivalence matters enormously on OMNI-MATH, and mis-scoring silently
poisons `D_off` at the root — every downstream stage inherits it.

**Log `FILTER_SAMPLES_DRAWN` and `REJECTION_SAMPLES_DRAWN`** (both scripts print them). The
paper's headline claim is a *compute-matched* 2×, and rejection sampling is a real cost that
must appear as a shaded offset on the FLOPs axis. Do not lose these numbers.

---

## Phase 4 — Training

```bash
MODE=mixed    bash configs/run_prefixrl.sh    # PrefixRL
MODE=noprefix bash configs/run_prefixrl.sh    # on-policy baseline
```

Run these **concurrently on different nodes**, not sequentially. You need both to claim
anything. Note the entrypoint module was renamed across SkyRL releases
(`skyrl_train.entrypoints.main_base` → `skyrl.train.entrypoints.main_base`) — confirm against
the tag you checked out.

### Watch, in priority order

1. **`all_negative_ratio` on no-prefix prompts** — fraction of prompts whose whole group scores
   zero. Fastest signal the method works: PrefixRL should push this well below the baseline.
   If it doesn't, stop and go back to Phase 3.
2. **Token entropy** — should stay roughly flat. (SFT+RL, by contrast, collapses it.) This is
   why `use_kl_loss=false`: a KL leash would confound the plot.
3. **Wall-clock and generated-token count per step.** PrefixRL's steps should be *cheaper* than
   the baseline's, because prefixed rollouts generate fewer tokens. This is not incidental —
   it is part of where the compute win comes from, and it means iteration-matched and
   FLOPs-matched curves diverge. You must plot both. Log from step 1.

---

## Not built yet — flag before starting, don't silently improvise

- **SFT+RL baseline.** This is the paper's *strongest* baseline and the 2× claim is measured
  against it. Needs an SFT loop on `D_off` outside SkyRL.
- **Importance-weighted off-policy RL and LUFFY baselines.** Only needed for the training-
  dynamics section. Skip for v1.
- **Eval harness** for held-out pass@k on AIME'25 / HMMT'25.

## Deliberate deviations from the paper — do not "fix" these without asking

- **Policy model.** The paper's π⁰ is Llama-3.1-8B-Instruct *distilled on OpenThoughtsV3*
  (Llama-3.1-8B is not a thinking model). No public checkpoint matches this — the OpenThinker3
  releases are Qwen2.5-based. We substitute `deepseek-ai/DeepSeek-R1-Distill-Llama-8B`: same
  Llama-3.1-8B backbone, already long-CoT, still weak enough on olympiad math that pass@512 ≈ 0
  holds. Nothing in the paper's claims depends on the distillation recipe. *(On B200s the real
  distill is now affordable — a day or two — so we may redo this later. Validate the pipeline
  on the substitute first.)*
- **Prefix source is cross-family** (`Qwen/Qwen3-4B`, not the policy itself). The paper
  explicitly validates this: Qwen3 prefixes work as well on a Llama policy as same-family ones.
  It is also far cheaper, because `D` is *defined* as problems π⁰ can't solve — so
  rejection-sampling π⁰ for a correct trace on those exact problems is near-hopeless by
  construction.
- **Cascaded difficulty filter** (pass@8 → 64 → 512) rather than flat pass@512, to cut cost by
  an order of magnitude. On B200s the flat version is affordable if we want it.

## Report back with

1. Which SkyRL tag you checked out, and whether the entrypoint is `skyrl_train.*` or `skyrl.*`.
2. Where `apply_chat_template` lives in that tag, and the patch diff.
3. The printed prefixed prompt from `--selftest`, verbatim.
4. The accuracy-vs-prefix-fraction curve from `03_prefix_cliff.py`. **Stop here and wait.**
5. `FILTER_SAMPLES_DRAWN` and `REJECTION_SAMPLES_DRAWN`.
