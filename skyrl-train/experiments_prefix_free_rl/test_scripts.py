import os
from vllm import LLM, SamplingParams

def main():
    os.environ["VLLM_USE_V1"] = "1"
    os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"

    llm = LLM(
        model="gpt2",
        tensor_parallel_size=1,
        dtype="float16",
        gpu_memory_utilization=0.1,
        disable_log_stats=True,
    )

    outputs = llm.generate(
        ["Hello from B200!"],
        SamplingParams(max_tokens=10)
    )

    print(outputs[0].outputs[0].text)

    del llm

if __name__ == "__main__":
    main()