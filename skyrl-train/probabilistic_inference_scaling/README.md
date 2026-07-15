# Probabilistic inference scaling (particle filtering)

Port of the particle-filtering / particle-Gibbs sampler from
**"Rollout Roulette: A Probabilistic Inference Approach to Inference-Time Scaling of LLMs
using Particle-Based Monte Carlo Methods"**
(Puri, Sudalairaj, Xu, Xu, Srivastava) — https://probabilistic-inference-scaling.github.io/,
arXiv:2502.01618 — onto SkyRL's own inference-engine client.

Not to be confused with "Sample, Don't Search: Rethinking Test-Time Alignment for Language
Models" (Faria & Smith, arXiv:2504.03790) — a different paper (QAlign, MCMC-based test-time
alignment) with a similarly-themed title but no relation to this port. An earlier version of
this README conflated the two; if you see that title elsewhere referencing this code, it's
this mix-up, not a second source.

## Where the algorithm lives upstream

The paper's authors' reference implementation is
[`its_hub`](https://github.com/Red-Hat-AI-Innovation-Team/its_hub) (Red Hat AI Innovation
Team), a standalone Python package — **not** built on any RL-training framework. It talks
to the policy model over an OpenAI-compatible HTTP endpoint (typically `vllm serve
<model>`) and scores partial trajectories with a separate process reward model (PRM),
served either through [`reward_hub`](https://github.com/Red-Hat-AI-Innovation-Team/reward_hub)
(same authors) or directly. The core algorithm is
`its_hub/core/algorithms/particle_gibbs.py`; step-chunked decoding is
`its_hub/core/lms/step_generation.py`.

`its_hub`'s own example (`examples/test_math_example.py`) pairs
`Qwen/Qwen2.5-Math-1.5B-Instruct` (policy) with `Qwen/Qwen2.5-Math-PRM-7B` (PRM) on MATH
problems — that's the paper's default configuration and the numbers in the "Key Results"
on the project page (Qwen2.5-Math-1.5B surpassing GPT-4o with 4 rollouts, etc.) are
specific to that pairing.

## What's in this folder

| File | its_hub source | What changed |
|---|---|---|
| `particle_filtering.py` | `core/algorithms/particle_gibbs.py` | Same math (inverse-sigmoid weighting, softmax resampling, systematic/multinomial resampling, ESS/entropy-based entropic annealing). Dropped `tools`/`tool_choice` passthrough (chat-tool-calling, unused here) and the `does_ancestor_sampling`/`does_lookahead_modulation` flags, which upstream only ever `raise NotImplementedError` — dead branches, not ported. |
| `step_generation.py` | `core/lms/step_generation.py` | Same step-boundary / stop-token logic. Dropped `tools`/`temperature_switch` (thinking-model-only feature, not needed for plain step-by-step math). |
| `language_model.py` | `core/lms/openai_lm.py` (`OpenAICompatibleLanguageModel`) | Rewritten against `skyrl_train.inference_engines.remote_inference_engine.RemoteInferenceEngine` instead of a hand-rolled `aiohttp` client, so it talks to a SkyRL-launched vLLM server (`skyrl_train.inference_engines.vllm.vllm_server`) the same way the rest of this repo does. Replicates the one behavior that matters for step-by-step decoding: `add_generation_prompt=False` + `continue_final_message=True`, so each step continues the same assistant turn instead of opening a new one. |
| `reward_model.py` | `core/reward_models/local_vllm_prm.py` | Same `reward_hub` vLLM backend its_hub uses, defaulted on — see "The `vllm>=0.14.0` pin" below for why that doesn't actually conflict with this repo's pinned vllm, plus a GPU-placement caveat. `backend="hf"` is available as a fallback. |
| `run_particle_filtering.py` | `examples/test_math_example.py` | Same test prompts and structure, `argparse`-driven; extended with dataset-driven evaluation (below) and repeated-run variance reduction -- not present in its_hub's example. |

Everything else (the resampling math, the ESS/entropy temperature schedules, the
inverse-sigmoid log-weight transform, `ParticleFiltering`/`EntropicParticleFiltering` as
special cases of `ParticleGibbs`) is a direct, line-by-line port.

Not ported from its_hub, added here for evaluation purposes:

| File | What it is |
|---|---|
| `voting.py` | Symbolic-equivalence grouping (`math_verify`-backed, same checker as grading) of a set of final answers for the same problem. Used only by `best_of_n.py`'s `selection="majority"` (self-consistency: which of the N *already-sampled* completions in one `BestOfN.ainfer()` call to report) -- NOT used for `--num-chains` (see below), which are independent repeated runs, not something to vote across. |
| `best_of_n.py` | `BestOfN`: the "naive" baseline the paper itself compares particle filtering against. Samples N full completions independently (no step interruption), scores all N with the same PRM, picks the argmax. |
| `run_benchmark.py` | Sweeps a list of budgets N, runs both `ParticleFiltering` and `BestOfN` over the same problem set at each N, prints an accuracy table and writes CSV. |

**Only plain `ParticleFiltering` (the paper's headline method) and now `BestOfN` are wired
into any script.** `EntropicParticleFiltering` and `ParticleGibbs(num_iterations > 1)` exist
in `particle_filtering.py` (ported, functional) but nothing here calls them yet -- no beam
search or other baseline is implemented either. See "Known gaps" below.

## Architecture

```
run_particle_filtering.py            run_benchmark.py (sweeps budgets, both methods)
        │                                     │
        ├─ StepLanguageModel (language_model.py)
        │     └─ RemoteInferenceEngine → vLLM server (policy model, run_policy_server.sh)
        │
        ├─ StepGeneration (step_generation.py)   -- chunks decoding into "\n\n"-separated steps
        │
        ├─ ProcessRewardModel (reward_model.py)          <- SHARED by both methods below
        │     └─ reward_hub.AutoRM (vllm backend by default; hf backend as a fallback)
        │
        ├─ ParticleFiltering (particle_filtering.py)  -- propagate → score → resample every step
        ├─ BestOfN (best_of_n.py)                     -- sample N full completions, score once
        │       └─ voting.py  -- selection="majority": self-consistency pick among BestOfN's own N samples
        │
        └─ --num-chains N on either method: repeat the WHOLE run N times per problem, average
           (independent draws for variance reduction -- not voting/ensembling across chains)
```

The policy and the PRM are two independent processes on (ideally) two different GPUs: the
policy is a long-running vLLM server you point `StepLanguageModel` at over HTTP; the PRM
loads in-process inside `run_particle_filtering.py`, as its own `vllm.LLM` pooling-model
instance (or a plain `transformers` forward pass with `--prm-backend hf`). This mirrors
`its_hub`'s own example exactly — a separate PRM instance from wherever the policy's
`vllm serve`/equivalent is running.

## Model choice

The paper/its_hub default policy is `Qwen/Qwen2.5-Math-1.5B-Instruct` — a math-finetuned
checkpoint. Per your instruction, this port defaults to
**`Qwen/Qwen2.5-1.5B-Instruct`** instead (`experiments_prefix_free_rl/common.py`'s
`POLICY_MODEL`), the plain instruction-tuned sibling, *not* the math-finetuned one. They're
the same base weight class and both non-thinking/ChatML, so the plumbing here doesn't care
which one you point it at — but the math-tuned variant is what the paper's headline numbers
were measured with, and expect a real accuracy gap between the two on MATH-style problems.
Swap `--policy-model` (or `DEFAULT_POLICY_MODEL` in `run_particle_filtering.py`) if you want
to reproduce the paper's actual numbers.

## The `vllm>=0.14.0` pin — verified not a real conflict

`its_hub`'s example uses `reward_hub.vllm.reward.VllmProcessRewardModel` for PRM speed,
and `reward_model.py` defaults to that too. At first glance this looks like a dependency
conflict: `reward_hub`'s `[vllm]` extra declares `vllm>=0.14.0`, and this repo pins
`vllm==0.13.0` (`pyproject.toml`) — installing `reward_hub[vllm]` into the shared `.venv`
would have pip/uv try to upgrade vllm project-wide, out from under the policy server and
the trainer.

But that constraint only fires if you request the `[vllm]` *extra*. Plain `reward_hub`
declares no vllm dependency at all, and Python doesn't check an unrequested extra's version
floor at import time — so `reward_hub.vllm.reward` imports and runs against whatever `vllm`
is already installed. Verified directly against this repo's `vllm==0.13.0`:
`Qwen2ForProcessRewardModel` is already a registered pooling-model architecture
(`vllm/model_executor/models/qwen2_rm.py`) and `LLM.encode(..., pooling_task=
"token_classify")` — exactly what `VllmProcessRewardModel.score()` calls — already exists.
A live run against `Qwen/Qwen2.5-Math-PRM-7B` came back with a real, in-range score
(`Supported tasks: ['token_classify']` → `SCORE RESULT: [0.84...]`). The `>=0.14.0` floor
in `reward_hub`'s packaging metadata is what they built/tested against, not a hard runtime
requirement.

**So: install with `uv pip install reward_hub` (no `[vllm]` extra), and this repo's
existing vllm==0.13.0 is enough.** Do not `pip install reward_hub[vllm]` — that extra's
resolver will try to bump vllm project-wide, which *is* the real conflict to avoid.
`backend="hf"` (`ProcessRewardModelConfig`) remains available with no vllm involvement at
all, for boxes without a vllm install. One `reward_hub` bug that path works around: its HF
backend (`reward_hub/hf/reward.py::HuggingFaceProcessRewardModel`) loads the model with
`AutoModel.from_pretrained(...)` and never calls `.to(device)` — it silently runs on CPU.
`ProcessRewardModel.__init__` moves the underlying module to `config.device` itself when
`backend="hf"`.

**GPU-placement caveat (vllm backend only):** `VllmProcessRewardModel.__init__` hardcodes
`LLM(model=..., tensor_parallel_size=1)` with no `distributed_executor_backend`/frontend-
multiprocessing knobs exposed, so the only way to pin it to a GPU is `CUDA_VISIBLE_DEVICES`
on the whole process. This repo has a documented, pre-existing issue exactly here (see
`tests/gpu/utils.py` ~line 502): vLLM 0.13+'s V1 engine spawns a multiprocess engine-core
that can lose CUDA context when `CUDA_VISIBLE_DEVICES` is restricted on the parent process
— their fix (`--distributed-executor-backend ray` + `--disable-frontend-multiprocessing`)
isn't exposed by `reward_hub`'s hardcoded `LLM(...)` call. Reproduced directly: setting
`CUDA_VISIBLE_DEVICES=1` before constructing `VllmProcessRewardModel` raised `RuntimeError:
CUDA driver initialization failed`; leaving it unset (engine takes the first visible GPU)
worked. If you need the PRM pinned to a specific non-default GPU on a box that hits this,
use `--prm-backend hf` instead — `.to(device)` has no multiprocessing involved.

## Running it

```bash
# 1. PRM scoring dependency -- NO [vllm] extra (see above: it works against this repo's
#    vllm==0.13.0 as-is; requesting the extra would try to upgrade vllm project-wide)
uv pip install reward_hub

# 2. Launch the policy vLLM server (GPU 0 by default)
bash probabilistic_inference_scaling/run_policy_server.sh

# 3. In another shell, run particle filtering (PRM takes the first visible GPU by default --
#    see the GPU-placement caveat above if you need it pinned elsewhere)
cd probabilistic_inference_scaling
uv run --isolated --extra vllm python run_particle_filtering.py
```

`--budget` is the number of particles (paper reports strong results at just 4-32).
`ParticleFiltering` uses `SelectionMethod.ARGMAX` by default (return the highest-weight
particle); pass `final_response_selection="sample"` to `ParticleFiltering(...)` in
`run_particle_filtering.py` to sample proportional to weight instead, matching the paper's
"typical set" framing more literally.

## Evaluation (accuracy)

`--dataset smoke` (the default) is the fixed `TEST_PROMPTS` list above -- no ground truth,
so it's ungraded and only useful for checking the policy-server/PRM plumbing works
end-to-end. To actually measure "what fraction of answers are right," pass a real dataset:

```bash
cd probabilistic_inference_scaling
uv run --isolated --extra vllm python run_particle_filtering.py \
    --dataset math500 --num-problems 50 --budget 8 --concurrency 4 --out results.jsonl
```

This pulls `(problem, ground_truth)` pairs from `HuggingFaceH4/MATH-500`'s test split (or
`lighteval/MATH-Hard`'s Level-5 train split with `--dataset math-hard`), runs particle
filtering per problem, and grades the returned transcript with `is_correct()` from
`experiments_prefix_free_rl/common.py` -- the same `math_verify`-backed symbolic-equivalence
checker (and last-`\boxed{}`-wins / threaded-timeout fixes) already used by that folder's
filtering/cliff scripts, reused here rather than duplicating a grader. Prints per-problem
correctness as it goes, a final accuracy line, and (with `--out`) per-problem jsonl
(`question`, `answer`, `responses`, `chain_correct`) for later inspection. `--concurrency`
runs multiple problems' particle-filtering loops concurrently against the same policy server
+ PRM (default 1 = sequential, matching the original smoke-test loop).

### Repeated runs per problem, for lower-variance accuracy (`--num-chains`)

A single particle-filtering run is itself stochastic (sampling temperature, resampling), so
one run per problem gives a noisy per-problem accuracy signal. `--num-chains N` runs N
independent, i.i.d. particle-filtering runs per problem concurrently -- these are **not**
combined/voted into a single answer; each is graded independently, and the reported accuracy
is the mean correctness across all `num_problems x N` (problem, chain) pairs. Same idea as
running an experiment with more seeds: more samples, same underlying accuracy, lower
variance in the estimate. (Contrast with `best_of_n.py`'s `selection="majority"`, which *does*
vote -- but across N samples generated as part of computing one answer, not across N
independent repetitions of the whole evaluation.)

`--num-chains` defaults to 1, so existing single-chain behavior/output is unchanged unless
you opt in. Note `--concurrency` bounds *problems* in flight, not individual chains -- with
`--num-chains N`, total concurrent particle-filtering runs is roughly `--concurrency x N`.

## Benchmarking: Particle Filtering vs. Best-of-N

```bash
cd probabilistic_inference_scaling
uv run --isolated --extra vllm python run_benchmark.py \
    --dataset math500 --num-problems 50 --budgets 4,8,16,32 --concurrency 4
```

Runs `ParticleFiltering` and `BestOfN` (`best_of_n.py`) over the same problem set at each
budget `N` in `--budgets`, printing a per-`(budget, method)` accuracy line as it goes and a
final markdown table (`--out sweep.csv` for the same data as CSV; `--out-jsonl-dir DIR` for
full per-problem detail per sweep point). Both methods are handed the *same*
`ProcessRewardModel` instance/config, so the only thing that differs between the PF and BoN
columns is *when* the PRM gets used to prune (every step vs. once at the end) -- not a
model or PRM swap. `--num-chains` (see above) applies to both methods identically.

**Not FLOPs-matched.** `N` here is the paper's own x-axis (particle/sample count), not a
compute-matched budget -- at the same `N`, particle filtering issues far more generation and
PRM-scoring calls than Best-of-N (`N` particles x up to `--max-steps` steps each, vs. `N`
single-shot completions). The per-method wall-clock printed on each row is the closest thing
to a compute proxy currently available; treat any PF > BoN gap at fixed `N` as partly a
"PF spends more compute" effect until that's controlled for.

**On parallelizing this further:** `--concurrency` bounds how many *problems* run
concurrently within one `(budget, method)` sweep point -- the remote policy server likely
has real headroom here via vLLM's own continuous batching, but the PRM is a single
in-process `vllm.LLM` pooling instance (see the GPU-placement caveat above), and whether
concurrent Python threads calling into it (via `asyncio.to_thread` in `reward_model.py`)
actually get batched safely by that one engine instance, rather than serializing or
racing, has not been verified here. Start `--concurrency` low (2-4) and confirm accuracy/
scores still look sane before raising it. Sweep points (different budgets/methods) are run
sequentially rather than also overlapped with each other, deliberately -- overlapping them
would multiply pressure on that same single PRM instance for a wall-clock win that's
unverified to be safe.

## Known gaps / things to verify before trusting numbers

- **Not benchmarked yet.** This is a faithful port of the algorithm and wiring, not a
  reproduction run — nobody has checked accuracy-vs-budget curves against the paper's
  Figure 2/3 on this stack yet. The `vllm==0.13.0`-vs-PRM question above was verified with a
  single live scoring call (real model, real score in range), not a throughput/accuracy run.
- **The evaluation harness itself (`--dataset`, `--num-chains`, `best_of_n.py`,
  `run_benchmark.py`, `voting.py`) has only been unit-checked offline** (imports resolve,
  `voting.majority_index` groups `0.5`/`\frac{1}{2}` correctly, CLIs parse) — no live run
  against a real policy server + PRM yet, so treat the plumbing as sound but any actual
  accuracy numbers it produces as unverified until you run it end-to-end.
- **No beam-search or other baseline besides Best-of-N.** `EntropicParticleFiltering` and
  `ParticleGibbs(num_iterations > 1)` are ported and functional in `particle_filtering.py`
  but nothing wires them up yet.
- **PRM throughput if you fall back to `--prm-backend hf`.** That path does one unbatched
  `transformers` forward pass per `ascore()` call; at `budget=32` with `max_steps=32` that's
  up to 1024 forward passes per problem. The default `vllm` backend batches through a real
  engine and doesn't have this problem.
- **`RemoteInferenceEngine` stop-string handling.** vLLM's `/v1/chat/completions` returns
  the stop string in the content when `include_stop_str_in_output=True` (needed so
  `StepGeneration` can see `\boxed` to detect completion) — verified against the request
  shape `its_hub`'s client sends, but not yet checked against a live server response here.
- No test coverage yet (no `tests/` in this folder). If you start relying on this,
  port over `its_hub`'s particle_gibbs tests as a starting point.
