# Launches a vLLM OpenAI-compatible server for the particle-filtering policy model.
# Mirrors examples/remote_inference_engine/run_vllm_server.sh (same command, sized for a
# single GPU + a 1.5B model instead of that example's 4-GPU setup).
#
# Usage: bash probabilistic_inference_scaling/run_policy_server.sh
# Then, in another shell (with the PRM on a different GPU, e.g. cuda:1):
#   cd probabilistic_inference_scaling && uv run --isolated --extra vllm python run_particle_filtering.py
#
# --max-model-len 16384 (was 4096): each step-generation call resends the prompt + every prior
# step as one growing "assistant partial turn" (step_generation.py's continuation prompting),
# so a particle running many/long steps (up to --max-steps) can overflow a small window well
# before it naturally reaches \boxed -- this was hit live as a ContextLengthExceeded mid-run.
# Qwen2.5-1.5B-Instruct's native max_position_embeddings is 32768, so there's still headroom
# to go higher if this recurs on unusually long problems.
#
# --max-num-seqs 1024: not an arbitrary round number -- vLLM's own get_batch_defaults()
# (engine/arg_utils.py) picks max_num_seqs=1024 (and max_num_batched_tokens=8192) specifically
# for GPUs with >=70GiB memory that aren't A100 (H100/H200/MI300x class) under
# UsageContext.OPENAI_API_SERVER -- confirmed this server runs under that exact usage context
# (vllm_server.py:46), and this box is an H200 (143GiB). The old 256 was silently overriding
# vLLM's own tuned default downward, not a deliberately-chosen safe ceiling. --max-num-batched-
# tokens is left unset so it auto-resolves to that same 8192 default rather than hardcoding a
# value that could drift from vLLM's own recommendation in a future version.
set -x

# HF_HUB_OFFLINE/TRANSFORMERS_OFFLINE alone don't prevent a network call here: transformers
# 4.57.3's _patch_mistral_regex() calls huggingface_hub.model_info() unconditionally for
# from_pretrained("Qwen/...") by repo id. _launch_policy_server.py stubs that call out; see
# its docstring.
# HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
CUDA_VISIBLE_DEVICES=${POLICY_GPU:-0} uv run --isolated --extra vllm "$(dirname "$0")/_launch_policy_server.py" \
    --model "${POLICY_MODEL:-Qwen/Qwen2.5-1.5B-Instruct}" \
    --tensor-parallel-size 1 \
    --host 127.0.0.1 \
    --port 8001 \
    --seed 42 \
    --max-model-len 16384 \
    --enable-prefix-caching \
    --enable-chunked-prefill \
    --dtype bfloat16 \
    --gpu-memory-utilization 0.9 \
    --enable-sleep-mode \
    --max-num-seqs 1024 \
    --trust-remote-code \
    --distributed-executor-backend mp \
    --worker-extension-cls skyrl_train.inference_engines.vllm.vllm_engine.WorkerWrap
