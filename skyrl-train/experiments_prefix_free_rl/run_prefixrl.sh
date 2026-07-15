#!/bin/bash
# PrefixRL. Sized for a small (1.5B) non-thinking policy on a SHARED box -- NOT the
# original 8x B200 / 8B-model sizing. See NUM_GPUS/GPU_IDS below to control footprint.
#
# There is NO custom trainer, NO custom advantage estimator, NO importance weighting.
# It is vanilla GRPO. The method lives entirely in the parquet.
set -x
# pipefail: without it, `uv run ... | tee log` reports tee's exit code (always 0), not
# uv run's -- a crashed training run would silently look like success to any caller (e.g.
# run_phase_a_comparison.sh's `set -e` loop) and it would proceed to the next MODE regardless.
set -o pipefail
DATA=${PREFIXRL_DATA:-$SCRATCH/data/prefixrl}
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# --- AFS is unreachable from Ray-spawned worker subprocesses on this box -------------
# Real $HOME here is /afs/cs.stanford.edu/u/... (AFS). Confirmed TWICE now that AFS throws
# PermissionError from inside Ray/vLLM worker subprocesses specifically (works fine in a
# plain login shell -- likely an AFS token that isn't available in that execution context):
#   1. `wandb login` / netrc reads -- worked around via NETRC below.
#   2. flashinfer's JIT cache (`pathlib.Path.home() / ".cache" / "flashinfer"`) -- crashed
#      training outright (PermissionError inside AsyncVLLMInferenceEngine/EngineCore_DP0).
# Rather than chasing every individual tool's cache-dir env var as each one trips over this
# (there will likely be more -- torch hub, triton, xdg dirs, etc. all default to $HOME too),
# fix it at the root: point HOME itself at LFS storage for this script's whole process tree.
# This is set BEFORE `ray.init()` is ever called (inside the training entrypoint below), so
# Ray's local workers -- forked/spawned from this process -- inherit it normally.
export HOME="${LFS_HOME:?LFS_HOME must be set}"

# --- CUDA_HOME / nvcc for JIT compilation (triton, torch inductor) ------------------
# Hit: `torch._inductor.exc.InductorError: PermissionError: [Errno 13] Permission denied:
# 'nvcc'` -- not a real permission bug on nvcc itself (verified: /usr/local/cuda-12.8/bin/nvcc
# is -rwxr-xr-x, root-owned, fine). CUDA_HOME/PATH were just empty in the subprocess that
# needed to exec nvcc (EngineCore_DP0 -- see prepare_runtime_environment()'s docstring in
# skyrl_train/utils/utils.py for why unlisted vars don't reach that deep). Blackwell needs
# CUDA >= 12.8 per 00_preflight.py's own floor -- pin to that version explicitly, don't rely
# on whatever `/usr/local/cuda` happens to symlink to.
export CUDA_HOME=/usr/local/cuda-12.8
export PATH="${CUDA_HOME}/bin${PATH:+:${PATH}}"

# --- HF cache: same multi-hop propagation gap, 4th instance -------------------------
# Hit: `ReadTimeoutError` on a HEAD request to huggingface.co for tokenizer_config.json --
# NOT a real "model not found" issue (the model IS fully cached locally). This script never
# exported HF_HOME/TRANSFORMERS_CACHE at all, so the deep subprocess fell back to HF's default
# cache path under $HOME -- which we just repointed at LFS storage above, i.e. an EMPTY
# directory -- forcing it onto the network for every file, where it hit a routine timeout.
# Defaults below follow init_vars.sh's own SCRATCH=$LFS_HOME/scratch, HF_HOME=$SCRATCH/hf
# convention -- NOT hardcoded absolute paths -- so this only guesses if the caller's shell
# hasn't already set these (in which case `:-` just forwards whatever's really there).
# HF_HUB_OFFLINE/TRANSFORMERS_OFFLINE: since everything needed IS already cached, skip network
# entirely rather than just widening the timeout -- eliminates this whole class of flakiness,
# not just this one instance of it.
export HF_HOME=${HF_HOME:-${SCRATCH:-$LFS_HOME/scratch}/hf}
export TRANSFORMERS_CACHE=${TRANSFORMERS_CACHE:-$LFS_HOME/.cache/huggingface}
# export HF_HUB_OFFLINE=1
# export TRANSFORMERS_OFFLINE=1

# --- make common.py importable inside Ray workers -----------------------------------
# skyrl_gym/envs/prefix_math/env.py (a COPY of experiments_prefix_free_rl/prefix_math_env.py,
# living in the separate skyrl-gym repo) does `from common import is_correct`. It gets
# instantiated via `skyrl_gym.make("prefix_math", ...)` inside a Ray task, so a plain
# sys.path hack in that file can't reliably reach common.py (different repo, and Ray workers
# don't share the launching shell's cwd/sys.path). Use SkyRL's existing PYTHONPATH-forwarding
# knob instead -- same explicit-forward mechanism already relied on for WANDB_API_KEY.
export SKYRL_PYTHONPATH_EXPORT=true
export PYTHONPATH="${SCRIPT_DIR}${PYTHONPATH:+:${PYTHONPATH}}"

# MODE=mixed     -> PrefixRL             (3:1 prefixed:no-prefix)
# MODE=noprefix  -> on-policy RL baseline
# MODE=prefix    -> back-generalization ablation (Fig 5): trains ONLY on prefixed problems,
#                   evaluates on no-prefix. Cheapest interesting result; needs no baseline.
MODE=${MODE:-mixed}

# MUST match common.POLICY_MODEL -- 04_build_dataset.py bakes the messages/prefix_continuation
# shape for THIS model family into the parquet at dataset-build time.
POLICY_MODEL=${POLICY_MODEL:-Qwen/Qwen2.5-1.5B-Instruct}

# --- GPU footprint -------------------------------------------------------------
# NUM_GPUS drives policy+ref (colocated, must match per validate_cfg) AND the inference
# engines (colocate_all=true requires num_policy_gpus == num_inference_engines * TP exactly --
# see skyrl_train/utils/utils.py's validate_cfg). We use NUM_GPUS independent single-GPU
# vLLM replicas (TP=1 each) rather than one engine sharded via TP=NUM_GPUS: for a 1.5B model,
# tensor-parallel communication overhead outweighs any benefit, and data-parallel replicas
# give more generation throughput instead.
#
# GPU_IDS pins the physical GPUs via CUDA_VISIBLE_DEVICES -- this is a SHARED box; check
# `nvidia-smi` before picking IDs so you don't collide with someone else's job. The two
# defaults below are a guess at what's free -- override explicitly, don't trust the default
# blindly.
NUM_GPUS=${NUM_GPUS:-2}
GPU_IDS=${GPU_IDS:-6,7}
export CUDA_VISIBLE_DEVICES="${GPU_IDS}"

# --- logging ---------------------------------------------------------------------
# wandb requires WANDB_API_KEY (validate_generator_cfg asserts this and crashes before
# training starts if it's unset).
#
# ~/.netrc lives on AFS (/afs/cs.stanford.edu/u/...) here, which throws PermissionError on
# stat/read from this box in this execution context (verified: both `wandb login` itself and
# a plain awk read of ~/.netrc hit "Permission denied", unrelated to file mode bits -- an AFS
# token issue, not something fixable from this script). So: use $LFS_HOME/.netrc instead, on
# local/LFS storage, no AFS involved. NETRC is a standard env var Python's `netrc` module
# (which `wandb login` itself uses) checks BEFORE falling back to ~/.netrc -- exporting it
# redirects wandb's own login/read path too, not just this script's key extraction.
export NETRC="${LFS_HOME:?LFS_HOME must be set}/.netrc"

# NOTE: trainer.logger is a plain `str` field in SkyRLConfig (skyrl_train/config/config.py),
# not a list -- logging to wandb AND tensorboard SIMULTANEOUSLY isn't supported by SkyRL's
# config as-is (Hydra/OmegaConf would reject a list value against a str-typed field). Pick
# one. Defaulting to wandb since it's the better tool for comparing mixed vs noprefix runs
# side by side (same trainer.project_name below, one run per MODE) -- override
# LOGGER=tensorboard if you'd rather stay fully local.
LOGGER=${LOGGER:-wandb}
if [[ "${LOGGER}" == "wandb" && -z "${WANDB_API_KEY}" ]]; then
  WANDB_API_KEY=$(awk '/machine api\.wandb\.ai/{f=1; next} f && /password/{print $2; exit}' "${NETRC}" 2>/dev/null)
  if [[ -z "${WANDB_API_KEY}" ]]; then
    echo "LOGGER=wandb but WANDB_API_KEY is unset and no api.wandb.ai entry was found in ${NETRC}." >&2
    echo "Either run 'wandb login' (it will now write to ${NETRC}, not ~/.netrc), export" >&2
    echo "WANDB_API_KEY manually, or set LOGGER=tensorboard." >&2
    exit 1
  fi
  export WANDB_API_KEY
fi

# Isolate each MODE's checkpoints/exports/tensorboard logs so mixed and noprefix runs (or
# repeated runs of the same mode) never clobber each other.
RUN_NAME="prefixrl-${MODE}-$(basename "${POLICY_MODEL}")-$(date +%Y%m%d-%H%M%S)"
RUN_DIR="${DATA}/runs/${RUN_NAME}"
mkdir -p "${RUN_DIR}"
LOG_FILE="${RUN_DIR}/run.log"

# Blackwell: FA3 is Hopper-only. Let vllm pick FlashInfer.
export VLLM_ATTENTION_BACKEND=${VLLM_ATTENTION_BACKEND:-FLASHINFER}

# THE TOKENIZATION PATCH. Without continue_final_message=True here, SkyRLGymGenerator's
# apply_chat_template calls (skyrl_train/generators/skyrl_gym_generator.py) terminate our
# prefix-bearing assistant message and open a NEW one -- the model reads the prefix as a
# finished answer and starts over. Training runs, loss drops, rewards are quietly terrible.
# (Also required the actual code patch in skyrl_gym_generator.py -- see
# PATCH_NOTES_continue_final_message.txt in the repo root; this config alone was not enough.)
#
# `+` PREFIX REQUIRED: generator.chat_template_kwargs defaults to {} (empty dict) in
# ppo_base_config.yaml -- Hydra/OmegaConf treats that as a struct with zero fields, so adding
# a brand-new key needs `+key=value`, not plain `key=value` (which only overwrites a key that
# already exists). Confirmed by the exact error this produces without it: "Could not override
# ...; Key 'continue_final_message' is not in struct". The config file's own comment for the
# analogous `engine_init_kwargs` field documents the same convention.
CHAT_TEMPLATE_KWARGS=(+generator.chat_template_kwargs.continue_final_message=true)

# Qwen3-hybrid-only (NOT Qwen2.5, NOT "any qwen"): Qwen3's stock template force-wraps the
# last assistant message in its own <think>...</think>, closing over whatever we send even
# under continue_final_message=True -- see experiments_prefix_free_rl/qwen_prefix_continuation.jinja2
# and common.py's build_messages()/_needs_qwen3_patch() for why. Qwen2.5 (plain ChatML, no
# <think>/reasoning_content handling at all) does NOT have this bug and must NOT match here --
# it already broke once (this used to be `*qwen*`, which silently misrouted Qwen2.5-Instruct
# through the Qwen3 template and would have dropped its default system prompt). DeepSeek and
# Qwen2.5 both need no override; leaving generator.chat_template unset falls back to each
# model's own (already continuation-safe) stock template.
CUSTOM_TEMPLATE_ARGS=()
if [[ "${POLICY_MODEL,,}" == *qwen3* ]]; then
  CUSTOM_TEMPLATE_ARGS=(
    generator.chat_template.source=file
    generator.chat_template.name_or_path="${SCRIPT_DIR}/qwen_prefix_continuation.jinja2"
  )
fi

# DIAGNOSTIC, OFF BY DEFAULT: reward/avg_raw_reward was exactly 0.0 for 15 consecutive training
# steps despite the offline cliff experiment (cliff.json) showing real signal (12-59% acc across
# our PREFIX_FRAC_LO/HI band). Root cause found and fixed: math_verify's default timeout uses
# signal.alarm(), which only works in the main thread -- but PrefixMathEnv.step() (-> is_correct())
# runs inside SkyRLGymGenerator's ThreadPoolExecutor, so every call silently raised and
# is_correct()'s `except Exception: return False` ate it, zeroing every reward regardless of
# correctness. Fixed in common.py's is_correct() (parsing_timeout=None / timeout_seconds=None).
# Re-enable this dump (uncomment the line below) only if you need to re-diagnose something
# similar -- it writes a full 1024-sample tensor to
# {export_path}/dumped_data/global_step_N_training_input.pkl EVERY step, so leave it off
# day-to-day. NOTE: can't just comment out `trainer.dump_data_batch=true \` in place down in the
# invocation below -- a comment mid-backslash-continuation silently truncates every argument
# after it (verified the hard way). Toggle via this array instead.
DEBUG_DUMP_ARGS=()
# DEBUG_DUMP_ARGS=(trainer.dump_data_batch=true)
#
# NB: entrypoint module was renamed across releases
# (skyrl_train.entrypoints.main_base -> skyrl.train.entrypoints.main_base).
# Confirm against your checked-out tag before running.
#
# RUNNER: defaults to plain `python -m`, i.e. whatever environment is ALREADY active in your
# shell (e.g. a tmux session with the right venv/conda env sourced) -- this is the common case
# and needs no `uv` at all. `uv run --isolated --extra vllm -m` is only needed if you're NOT
# already inside an environment with skyrl_train + its vllm extras installed (uv resolves and
# isolates those deps itself); override with RUNNER="uv run --isolated --extra vllm -m" if
# that's your situation instead. Verify your active env actually has the right deps before
# relying on the plain-python default: `python -c "import skyrl_train, vllm"`.
RUNNER=${RUNNER:-python -m}
${RUNNER} skyrl_train.entrypoints.main_base \
  data.train_data="['${DATA}/train_${MODE}.parquet']" \
  data.val_data="['${DATA}/validation.parquet']" \
  \
  trainer.policy.model.path="${POLICY_MODEL}" \
  trainer.strategy=fsdp2 \
  trainer.placement.colocate_all=true \
  trainer.placement.policy_num_gpus_per_node=${NUM_GPUS} \
  trainer.placement.ref_num_gpus_per_node=${NUM_GPUS} \
  \
  trainer.algorithm.advantage_estimator="grpo" \
  trainer.algorithm.use_kl_loss=false \
  trainer.policy.optimizer_config.lr=1.0e-6 \
  trainer.policy.optimizer_config.max_grad_norm=1.0 \
  \
  trainer.train_batch_size=64 \
  trainer.policy_mini_batch_size=32 \
  generator.n_samples_per_prompt=16 \
  trainer.epochs=20 \
  \
  trainer.max_prompt_length=32768 \
  generator.max_input_length=32768 \
  generator.sampling_params.max_generate_length=24576 \
  generator.sampling_params.temperature=1.0 \
  generator.sampling_params.top_p=1.0 \
  generator.num_inference_engines=${NUM_GPUS} \
  generator.inference_engine_tensor_parallel_size=1 \
  generator.gpu_memory_utilization=0.85 \
  \
  "${CHAT_TEMPLATE_KWARGS[@]}" \
  "${CUSTOM_TEMPLATE_ARGS[@]}" \
  \
  environment.env_class=prefix_math \
  trainer.eval_before_train=true \
  trainer.eval_interval=10 \
  generator.eval_n_samples_per_prompt=8 \
  trainer.dump_eval_results=true \
  "${DEBUG_DUMP_ARGS[@]}" \
  trainer.ckpt_path="${RUN_DIR}/ckpts" \
  trainer.export_path="${RUN_DIR}/exports" \
  trainer.logger=${LOGGER} \
  trainer.project_name=prefixrl \
  trainer.run_name="${RUN_NAME}" \
  2>&1 | tee "${LOG_FILE}"
EXIT_CODE=$?

# pipefail (set above) makes $? here reflect the actual training command's exit code, not
# tee's -- but that alone doesn't STOP the script or propagate failure to a caller (e.g.
# run_phase_a_comparison.sh's `set -e` loop). Without this explicit check, a crashed run
# (uv/python not found, OOM, config error, anything) would print "Run finished" below
# regardless and the comparison script would silently move on to the next MODE as if nothing
# went wrong -- exactly what happened before this check existed.
if [[ ${EXIT_CODE} -ne 0 ]]; then
  echo "FAILED (exit ${EXIT_CODE}). Full log: ${LOG_FILE}" >&2
  exit ${EXIT_CODE}
fi

echo "Run finished. Full log: ${LOG_FILE}"
echo "Watch accuracy with: grep 'eval/all/avg_score' ${LOG_FILE}"
if [[ "${LOGGER}" == "tensorboard" ]]; then
  echo "Or: tensorboard --logdir ${RUN_DIR}"
fi

# --- knob notes (B200-specific) ----------------------------------------------
#
# max_prompt_length / max_input_length = 32768 : we have 180GB/GPU, so prefixes NEVER need
#   truncating. This is the single most important number in the file. A 40-80% prefix of a
#   long CoT is thousands of tokens. If it gets left-truncated you destroy the
#   strategy-revealing state that is the entire mechanism, and you run an experiment
#   guaranteed to show the method doesn't work for reasons unrelated to the method.
#   MUST be equal for single-turn generation (generator.max_turns==1, our case) --
#   validate_generator_cfg asserts trainer.max_prompt_length == generator.max_input_length
#   and crashes at startup otherwise.
#
# n_samples_per_prompt=16 : matters MORE here than in normal RL. On hard problems the
#   group reward is nearly all-zero, so GRPO's group-mean baseline is estimated from a
#   degenerate group. Larger n buys variance reduction exactly where the method is fragile.
#
# train_batch_size=64 / policy_mini_batch_size=32 : NOT the original 8B-model-scale values
# (512 / 256) -- main_base.py asserts `len(prompts_dataset) >= train_batch_size` at startup,
# and our actual dataset is tiny (train_noprefix.parquet=93 rows, train_mixed.parquet=372
# rows; verified by reading the parquets directly). 64 fits comfortably under BOTH so the same
# value works for every MODE. Must stay evenly divisible (train_batch_size %
# policy_mini_batch_size == 0, validate_batch_sizes asserts this) and <= the SMALLEST
# train_{mode}.parquet you'll actually launch -- recheck row counts if PREFIX_FRAC_LO/HI,
# N_PREFIXES_PER_PROBLEM, or the upstream hard-problem pool size ever change.
#
# eval_n_samples_per_prompt=8 : our validation set is small (dozens of problems, not
#   thousands) -- a single sample per eval prompt (the SkyRL default) gives a very noisy
#   accuracy estimate. 8 samples/prompt trades eval cost for a materially less noisy
#   eval/all/avg_score reading.
#
# use_kl_loss=false : the paper's central claim is that PrefixRL preserves token entropy
#   WITHOUT off-policy supervision. A KL leash to the ref model confounds the entropy plot,
#   which is one of the key deliverables.
#
# bf16 only. No FP8. No FA3 (Hopper-only).
#
# GROUPING: each PREFIXED PROBLEM is its own GRPO group. A 40%-prefix and an 80%-prefix of
#   the same x have very different pass rates; pooling them by orig_uid gives a baseline
#   that systematically under-credits the harder variant. SkyRL groups by prompt uid, which
#   is already correct -- just never merge rows by orig_uid anywhere.
