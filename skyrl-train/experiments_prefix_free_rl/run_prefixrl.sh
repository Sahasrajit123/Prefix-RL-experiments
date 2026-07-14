#!/bin/bash
# PrefixRL. 8x B200 (180GB each). NOT Ampere -- the node name lies.
#
# There is NO custom trainer, NO custom advantage estimator, NO importance weighting.
# It is vanilla GRPO. The method lives entirely in the parquet.
set -x
DATA=${PREFIXRL_DATA:-$SCRATCH/data/prefixrl}
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# MODE=mixed     -> PrefixRL             (3:1 prefixed:no-prefix)
# MODE=noprefix  -> on-policy RL baseline
# MODE=prefix    -> back-generalization ablation (Fig 5): trains ONLY on prefixed problems,
#                   evaluates on no-prefix. Cheapest interesting result; needs no baseline.
MODE=${MODE:-mixed}

# MUST match common.POLICY_MODEL -- 04_build_dataset.py bakes the messages/prefix_continuation
# shape for THIS model family into the parquet at dataset-build time.
POLICY_MODEL=${POLICY_MODEL:-deepseek-ai/DeepSeek-R1-Distill-Llama-8B}

# Blackwell: FA3 is Hopper-only. Let vllm pick FlashInfer.
export VLLM_ATTENTION_BACKEND=${VLLM_ATTENTION_BACKEND:-FLASHINFER}

# THE TOKENIZATION PATCH. Without continue_final_message=True here, SkyRLGymGenerator's
# apply_chat_template calls (skyrl_train/generators/skyrl_gym_generator.py) terminate our
# prefix-bearing assistant message and open a NEW one -- the model reads the prefix as a
# finished answer and starts over. Training runs, loss drops, rewards are quietly terrible.
CHAT_TEMPLATE_KWARGS=(generator.chat_template_kwargs.continue_final_message=true)

# Qwen-only: Qwen3's stock template force-wraps the last assistant message in its own
# <think>...</think>, closing over whatever we send even under continue_final_message=True --
# see experiments_prefix_free_rl/qwen_prefix_continuation.jinja2 and common.py's
# build_messages()/_is_qwen() for why. DeepSeek needs no override; leaving
# generator.chat_template unset falls back to its own (already continuation-safe) template.
CUSTOM_TEMPLATE_ARGS=()
if [[ "${POLICY_MODEL,,}" == *qwen* ]]; then
  CUSTOM_TEMPLATE_ARGS=(
    generator.chat_template.source=file
    generator.chat_template.name_or_path="${SCRIPT_DIR}/qwen_prefix_continuation.jinja2"
  )
fi

# NB: entrypoint module was renamed across releases
# (skyrl_train.entrypoints.main_base -> skyrl.train.entrypoints.main_base).
# Confirm against your checked-out tag before running.
uv run --isolated --extra vllm -m skyrl_train.entrypoints.main_base \
  data.train_data="['${DATA}/train_${MODE}.parquet']" \
  data.val_data="['${DATA}/validation.parquet']" \
  \
  trainer.policy.model.path="${POLICY_MODEL}" \
  trainer.strategy=fsdp2 \
  trainer.placement.colocate_all=true \
  trainer.placement.policy_num_gpus_per_node=8 \
  trainer.placement.ref_num_gpus_per_node=8 \
  \
  trainer.algorithm.advantage_estimator="grpo" \
  trainer.algorithm.use_kl_loss=false \
  trainer.policy.optimizer_config.lr=1.0e-6 \
  trainer.policy.optimizer_config.max_grad_norm=1.0 \
  \
  trainer.train_batch_size=512 \
  generator.n_samples_per_prompt=16 \
  trainer.epochs=20 \
  \
  generator.max_input_length=32768 \
  generator.sampling_params.max_generate_length=24576 \
  generator.sampling_params.temperature=1.0 \
  generator.sampling_params.top_p=1.0 \
  generator.num_inference_engines=8 \
  generator.inference_engine_tensor_parallel_size=1 \
  generator.gpu_memory_utilization=0.85 \
  \
  "${CHAT_TEMPLATE_KWARGS[@]}" \
  "${CUSTOM_TEMPLATE_ARGS[@]}" \
  \
  environment.env_class=prefix_math \
  trainer.eval_before_train=true \
  trainer.eval_interval=10 \
  trainer.logger=wandb \
  trainer.project_name=prefixrl \
  trainer.run_name="prefixrl-${MODE}-$(basename "${POLICY_MODEL}")"

# --- knob notes (B200-specific) ----------------------------------------------
#
# max_input_length=32768 : we have 180GB/GPU, so prefixes NEVER need truncating.
#   This is the single most important number in the file. A 40-80% prefix of a long CoT
#   is thousands of tokens. If it gets left-truncated you destroy the strategy-revealing
#   state that is the entire mechanism, and you run an experiment guaranteed to show the
#   method doesn't work for reasons unrelated to the method.
#
# n_samples_per_prompt=16 : matters MORE here than in normal RL. On hard problems the
#   group reward is nearly all-zero, so GRPO's group-mean baseline is estimated from a
#   degenerate group. Larger n buys variance reduction exactly where the method is fragile.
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
