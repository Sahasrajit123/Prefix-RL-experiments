# Launches a vLLM OpenAI-compatible server for the particle-filtering policy model.
# Mirrors examples/remote_inference_engine/run_vllm_server.sh (same command, sized for a
# single GPU + a 1.5B model instead of that example's 4-GPU setup).
#
# Usage: bash probabilistic_inference_scaling/run_policy_server.sh
# Then, in another shell (with the PRM on a different GPU, e.g. cuda:1):
#   cd probabilistic_inference_scaling && uv run --isolated --extra vllm python run_particle_filtering.py
set -x

CUDA_VISIBLE_DEVICES=${POLICY_GPU:-0} uv run --isolated --extra vllm -m skyrl_train.inference_engines.vllm.vllm_server \
    --model "${POLICY_MODEL:-Qwen/Qwen2.5-1.5B-Instruct}" \
    --tensor-parallel-size 1 \
    --host 127.0.0.1 \
    --port 8001 \
    --seed 42 \
    --max-model-len 4096 \
    --enable-prefix-caching \
    --enable-chunked-prefill \
    --dtype bfloat16 \
    --gpu-memory-utilization 0.9 \
    --enable-sleep-mode \
    --max-num-seqs 256 \
    --trust-remote-code \
    --distributed-executor-backend mp \
    --worker-extension-cls skyrl_train.inference_engines.vllm.vllm_engine.WorkerWrap
