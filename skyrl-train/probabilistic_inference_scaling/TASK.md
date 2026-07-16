# TASK: Run and validate the particle-filtering eval harness

You are picking up a **built but never live-run** evaluation harness for particle-based
inference-time scaling on math problems. Every piece below compiles, imports cleanly, and has
been unit-checked offline (arg parsing, math-answer grading, majority-vote grouping) — but
nothing has been run end-to-end against a real policy server + PRM yet, because every GPU on
the box this was built on was occupied by other users' jobs the whole time. **Your first job
is to actually run it and report real numbers.**

Paper: *"Rollout Roulette: A Probabilistic Inference Approach to Inference-Time Scaling of
LLMs using Particle-Based Monte Carlo Methods"* (Puri, Sudalairaj, Xu, Xu, Srivastava,
arXiv:2502.01618). Do not cite this as "Sample, Don't Search: Rethinking Test-Time Alignment
for Language Models" — that's a *different* paper (Faria & Smith, arXiv:2504.03790) that an
earlier pass mistakenly conflated this with. See `README.md`'s top section for the full note.

All code lives in `probabilistic_inference_scaling/`. Read `README.md` in that folder first —
it has the full architecture diagram, file-by-file attribution to the `its_hub` reference
implementation, and several hard-won caveats (GPU placement for the PRM, a vllm version-pin
non-issue, stop-string handling) that this file only summarizes.

## Hardware

Needs **two free GPUs** (policy model + PRM can share one GPU if desperate, but the README
recommends separate ones). Nothing here is architecture-specific:
- `--dtype bfloat16` only, no FP8 — works on Ampere (A100) and Hopper (H200) alike.
- `vllm==0.13.0` (this repo's pin) supports both.
- Memory floor is low: policy (`Qwen2.5-1.5B-Instruct`) ~3GB bf16, PRM
  (`Qwen2.5-Math-PRM-7B`) ~15GB bf16 — any 24GB+ GPU pair works.

**Check `nvidia-smi` before starting** — on the box this was developed on, all 8 GPUs were
saturated by other users' training/inference jobs for the entire session. If that's still true,
find a free pair elsewhere (a different node, or GPUs freed up since) rather than fighting for
scraps on a maxed-out box.

## Phase 0 — Preflight

```bash
cd probabilistic_inference_scaling
uv pip install reward_hub        # NO [vllm] extra -- see README's "vllm>=0.14.0 pin" section
                                  # for why the extra would try to upgrade this repo's pinned
                                  # vllm==0.13.0 project-wide. Do not add the extra.
```

This install is deliberately manual, not a declared `pyproject.toml` dependency -- don't try to
"fix" that by adding it. `uv lock` was actually attempted with `reward_hub` in a new optional
extra and it fails unconditionally: older `reward-hub` releases (<=0.1.1) pin
`datasets>=2.18.0,<4.0.0`, which conflicts with this repo's own `datasets>=4.0.0`; newer
releases conflict with the `harbor` extra's `litellm`/`uvicorn` requirements instead. There's no
version that satisfies both, so it has to stay outside the lock, installed straight into the
persistent `.venv`.

`math_verify` used to have the same undeclared-dependency problem (`ModuleNotFoundError` under
`--isolated`, since it's imported unconditionally in `experiments_prefix_free_rl/common.py`) but
that one *did* fit cleanly in the lock and is now a normal `pyproject.toml` dependency -- no
manual install needed for it.

Confirm you're on the right git state before doing anything else:
```bash
git branch --show-current   # should be prob_inference
git remote -v               # origin -> https://github.com/Sahasrajit123/Prefix-RL-experiments.git
                             # (this is a personal fork, not the upstream SkyRL org repo --
                             # normal `git push` here is fine, it's the intended remote)
git status                  # should be clean; everything through this TASK.md is already
                             # committed (74de4237, "Init version inference") and pushed
```

## Phase 1 — Smoke test (no dataset, just confirm the plumbing works)

```bash
# Terminal 1 -- policy vLLM server, GPU 0 by default (override with POLICY_GPU=N)
bash probabilistic_inference_scaling/run_policy_server.sh

# Terminal 2 -- PRM takes the first visible GPU by default; see README's GPU-placement
# caveat if you need it pinned elsewhere (--prm-backend hf --prm-device cuda:1)
cd probabilistic_inference_scaling
uv run --extra vllm python run_particle_filtering.py
```

**Do not run this as `uv run --isolated --extra vllm --with reward_hub ...`.** That combination
has been observed to be non-deterministic: two back-to-back runs of the identical command hit
two different failures -- one crashed with `RuntimeError: operator torchvision::nms does not
exist` deep inside `AutoRM.load()`, the other failed immediately at `from reward_hub import
AutoRM` with an `ImportError`. `--with` isn't locked, so folding `reward_hub` into an `--isolated`
resolve forces a fresh solve of the whole graph (including `torch`/`torchvision`) every time, and
it isn't reliably landing on the same versions. Plain `--isolated --extra vllm` (no `--with`) has
been confirmed to reliably resolve a matched `torch==2.9.0+cu128` / `torchvision==0.24.0+cu128`
pair -- that mismatch is what `torchvision::nms` missing means when it shows up, so pin
`torchvision==0.24.0` in `pyproject.toml`'s `vllm` extra if it recurs outside `--with`. The
non-isolated command above sidesteps the whole issue: it uses this repo's persistent `.venv`,
where `reward_hub` was installed once in Phase 0 and torch/torchvision are already a known-good
matched pair -- `uv run`'s implicit sync is inexact by default (confirmed empirically), so it
won't get pruned.

**Always keep `--extra vllm` on every `uv run` in this doc, even though `vllm` is already sitting
in the `.venv`.** `vllm` itself, `torch==2.9.0`, `torchvision==0.24.0`, `flash-attn`, and
`flashinfer-python`/`flashinfer-jit-cache` all live *only* inside the `vllm` extra block in
`pyproject.toml` -- none of them are base `dependencies`. Drop the flag and `uv run`'s sync only
targets the base dependency set; it stops knowing or caring about that extra's pins for that
invocation. It would still *appear* to work today, purely because those packages are already
installed from earlier syncs that did include `--extra vllm`, combined with `uv run`'s inexact
sync not proactively removing them -- that's leftover state, not a guarantee. The moment this
`.venv` gets rebuilt fresh (new machine, `--isolated`, `.venv` wiped, a `uv sync --exact`),
running without `--extra vllm` would leave `vllm`/`torch`/`torchvision` either missing or
unpinned -- exactly the drift this whole file exists to prevent.

Expect: 4 hardcoded math prompts, each solved via particle filtering (`--budget 8` particles
by default), printed responses, no accuracy line (no ground truth in smoke mode). **If this
doesn't work, stop here — nothing downstream will either.** Report the exact error if it
fails; the most likely failure points per the README are (a) the PRM's `CUDA_VISIBLE_DEVICES`
placement (vLLM V1 engine-core losing CUDA context — see README) or (b) the
`include_stop_str_in_output` stop-string handling, which was reasoned through but never
checked against a live server response.

## Phase 2 — Real accuracy: does particle filtering actually get problems right

```bash
uv run --extra vllm python run_particle_filtering.py \
    --dataset math500 --num-problems 50 --budget 8 --concurrency 4 --out results.jsonl
```

(No `--isolated`, no `--with reward_hub` -- see Phase 1's note above for why.)

Pulls 50 real MATH-500 problems, grades each final answer with `math_verify`-backed symbolic
equivalence (via `experiments_prefix_free_rl/common.py::is_correct`, reused not
reimplemented). Report the final `Accuracy: k/n = xx.x%` line and the path to `results.jsonl`.

Optionally add `--num-chains 4` to get a lower-variance accuracy estimate — this runs 4
independent, i.i.d. particle-filtering passes per problem and averages correctness across all
`50 x 4` outcomes. **This is not majority voting or an ensemble** — each chain is graded
independently; see `README.md`'s "Repeated runs per problem" section if this is unclear before
touching the code.

## Phase 3 — Benchmark: particle filtering vs. its own Best-of-N baseline

```bash
uv run --extra vllm python run_benchmark.py \
    --dataset math500 --num-problems 50 --budgets 4,8,16,32 --concurrency 4 \
    --out sweep.csv
```

(No `--isolated`, no `--with reward_hub` -- see Phase 1's note above for why.)

Runs both `ParticleFiltering` and `BestOfN` (`best_of_n.py`) over the same 50 problems at each
budget in `{4,8,16,32}`, sharing the same PRM instance so the only variable is *when* the PRM
prunes (every step vs. once at the end). Report the printed markdown table and `sweep.csv`.

**Start `--concurrency` low (2-4).** The PRM is a single in-process `vllm.LLM` pooling
instance; whether concurrent scoring calls from multiple problems actually get batched safely
by that one engine, rather than serializing or racing, has never been checked under load. If
you raise concurrency, sanity-check a few PRM scores/accuracy numbers still look reasonable
before trusting a big run.

## Known gaps — flag before "fixing" silently

- **No live run has ever happened.** Every number this harness would produce is currently
  unverified. That's the whole point of this task.
- **No beam-search or other baseline besides Best-of-N.** `EntropicParticleFiltering` and
  `ParticleGibbs(num_iterations > 1)` are ported and functional in `particle_filtering.py` but
  nothing wires them up.
- **PRM concurrent-call safety is unverified** (see Phase 3).
- Default policy model is `Qwen/Qwen2.5-1.5B-Instruct` (plain instruction-tuned), **not** the
  paper's math-finetuned `Qwen/Qwen2.5-Math-1.5B-Instruct`. This was a deliberate choice, not
  an oversight — see README's "Model choice" section. Swap `--policy-model` if you want numbers
  comparable to the paper's own.
- **`uv run --isolated --extra vllm --with reward_hub ...` is non-deterministic** and should be
  avoided (see Phase 1). Confirmed via a minimal standalone debug venv, built with only
  `torch==2.9.0+cu128` + `torchvision==0.24.0+cu128` (from the `pytorch-cu128` index) +
  `transformers==4.57.3` (this repo's exact locked version) + `reward_hub`, nothing else:
  `AutoRM.load('Qwen/Qwen2.5-Math-PRM-7B', load_method='hf')` succeeds cleanly at those exact
  pins -- no `torchvision::nms` error. So `reward_hub`'s HF backend is **not** fundamentally
  broken against this stack; the crash is purely an artifact of `--with` not being locked, so
  folding `reward_hub` into an `--isolated` resolve re-derives the whole graph fresh each time
  with no guarantee of landing on the project's known-good pins (one attempt floated
  `transformers` to an unpinned `5.14.0`, which breaks the model's custom remote code a
  different way: `AttributeError: 'Qwen2RMConfig' object has no attribute 'pad_token_id'`).
  Use the plain (non-isolated) `uv run --extra vllm` command -- it uses this repo's persistent
  `.venv`, already pinned correctly, and has been reliable.

## Debugging appendix — minimal repro venv for dependency issues

The `torchvision::nms` investigation above used a throwaway venv (built under a Claude session's
scratchpad, so it no longer exists) to isolate `reward_hub` + `torch`/`torchvision` from the rest
of this project's dependency graph. If a similar dependency-resolution bug shows up again (in
`reward_hub`, or anything else pulled in via `--with` rather than `pyproject.toml`), rebuild the
same kind of minimal venv rather than debugging inside the full `--isolated --extra vllm`
resolution -- it's much faster to reason about with only 4 packages instead of ~200.

```bash
# 1. Fresh venv, wherever's convenient (not tracked by this repo -- pick a scratch path)
uv venv /path/to/debug-venv --python 3.12

# 2. Pin torch/torchvision to exactly what this repo's `vllm` extra locks (check
#    `uv pip list | grep -iE "^torch |^torchvision"` in the main .venv if these drift)
uv pip install --python /path/to/debug-venv/bin/python \
    "torch==2.9.0" "torchvision==0.24.0" --index-url https://download.pytorch.org/whl/cu128

# 3. Pin transformers to this repo's exact locked version too -- letting it float to
#    latest is what caused a second, unrelated crash the first time this was tried
#    (`AttributeError: 'Qwen2RMConfig' object has no attribute 'pad_token_id'`, from
#    transformers 5.x breaking Qwen2.5-Math-PRM-7B's custom remote code). Check the
#    current pin with: grep -n 'name = "transformers", version' ../uv.lock
uv pip install --python /path/to/debug-venv/bin/python "transformers==4.57.3" reward_hub

# 4. Reproduce/test in isolation
/path/to/debug-venv/bin/python -c "
from reward_hub import AutoRM
m = AutoRM.load('Qwen/Qwen2.5-Math-PRM-7B', load_method='hf')
print('load OK:', type(m))
"
```

**This venv is deliberately minimal** -- it only has what's needed to reproduce the specific
`reward_hub`/PRM-loading bug, not the full `run_particle_filtering.py` script (which additionally
needs `vllm`, `math_verify`, etc.). Don't try to run the actual eval harness from it; use it only
to isolate a suspected dependency conflict, confirm the fix, then apply that fix to `pyproject.toml`
or to the manual-install instructions above and go back to the real `.venv` for actual runs.

## Report back with

1. Which GPUs you ran on (model, count) and confirmation both processes stayed up through a
   full run.
2. Whether `reward_hub` installed clean with no vllm-extra conflict (manual `uv pip install
   reward_hub` into the persistent `.venv` -- confirmed this can't be a declared dependency,
   see Phase 0).
3. Phase 1's pass/fail and, if it failed, the exact traceback.
4. Phase 2's accuracy line and `results.jsonl`.
5. Phase 3's markdown table and `sweep.csv`.
6. Any concurrency-related weirdness (garbage PRM scores, hangs, CUDA errors) observed while
   raising `--concurrency` above the conservative default.
