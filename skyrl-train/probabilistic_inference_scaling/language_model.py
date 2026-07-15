"""Thin adapter around SkyRL's own inference-engine client.

its_hub (the reference implementation this package ports, see README.md) talks to the
policy model through its own hand-rolled `OpenAICompatibleLanguageModel`, which POSTs
chat messages to `<endpoint>/chat/completions`. SkyRL already ships the equivalent
client -- `skyrl_train.inference_engines.remote_inference_engine.RemoteInferenceEngine`
-- pointed at a vLLM server launched via `skyrl_train.inference_engines.vllm.vllm_server`
(see run_policy_server.sh). Reusing it means weight-sync / sleep / wake_up etc. all keep
working if this sampler is later pointed at a server a live SkyRL training run owns,
instead of writing a second HTTP client.

The one behavior particle filtering needs that a generic chat client doesn't usually
expose: mid-turn continuation. Each particle's `steps_so_far` is rendered as a partial
*assistant* message, and the next step must be generated as a continuation of it (no
fresh assistant turn, no re-opening chat-template boilerplate). vLLM's OpenAI-compatible
server supports this via `add_generation_prompt=False` + `continue_final_message=True`
in `extra_body` -- this is exactly what its_hub's client sets, and what we replicate
below.
"""

import asyncio
from dataclasses import dataclass

from skyrl_train.inference_engines.remote_inference_engine import RemoteInferenceEngine

ChatMessage = dict  # {"role": "user" | "assistant", "content": str}


@dataclass
class StepLMConfig:
    endpoint: str  # host:port of a running vLLM server, e.g. "127.0.0.1:8001"
    model_name: str
    system_prompt: str | None = None
    max_concurrency: int = 64


class StepLanguageModel:
    """Chat-completion client used by StepGeneration to sample one step at a time.

    Wraps `RemoteInferenceEngine.chat_completion`, which just forwards a raw JSON body to
    `<endpoint>/v1/chat/completions` -- so this class only needs to build that body
    correctly, not reimplement HTTP/retry plumbing.
    """

    def __init__(self, config: StepLMConfig):
        self._engine = RemoteInferenceEngine(
            url=config.endpoint,
            model_name=config.model_name,
            engine_backend="vllm",
            tokenizer=None,  # only used by .generate()/token-in-token-out, which we don't call
        )
        self.model_name = config.model_name
        self.system_prompt = config.system_prompt
        self._semaphore = asyncio.Semaphore(config.max_concurrency)

    def _build_request(
        self,
        messages: list[ChatMessage],
        stop: str | None,
        max_completion_tokens: int | None,
        temperature: float | None,
        include_stop_str_in_output: bool,
    ) -> dict:
        if self.system_prompt:
            messages = [{"role": "system", "content": self.system_prompt}, *messages]

        body = {"model": self.model_name, "messages": messages}
        if stop is not None:
            body["stop"] = stop
        if max_completion_tokens is not None:
            body["max_completion_tokens"] = max_completion_tokens
        if temperature is not None:
            body["temperature"] = temperature

        # vLLM-specific continuation controls, mirroring its_hub's OpenAICompatibleLanguageModel.
        # Required whenever the trajectory-so-far is fed back as a partial assistant turn (i.e.
        # every step after the first) -- without this, vLLM appends a fresh assistant turn
        # instead of resuming inside the existing one.
        extra_body = {"include_stop_str_in_output": include_stop_str_in_output}
        if messages[-1]["role"] == "assistant":
            extra_body["add_generation_prompt"] = False
            extra_body["continue_final_message"] = True
            body["add_generation_prompt"] = False
            body["continue_final_message"] = True
        body["extra_body"] = extra_body
        body["include_stop_str_in_output"] = include_stop_str_in_output
        return body

    async def agenerate_one(
        self,
        messages: list[ChatMessage],
        stop: str | None = None,
        max_completion_tokens: int | None = None,
        temperature: float | None = None,
        include_stop_str_in_output: bool = True,
    ) -> str:
        body = self._build_request(
            messages, stop, max_completion_tokens, temperature, include_stop_str_in_output
        )
        async with self._semaphore:
            response = await self._engine.chat_completion({"json": body})
        if "error" in response:
            raise RuntimeError(f"chat_completion failed: {response['error']}")
        return response["choices"][0]["message"]["content"] or ""

    async def agenerate(
        self,
        messages_lst: list[list[ChatMessage]],
        stop: str | None = None,
        max_completion_tokens: int | None = None,
        temperature: float | list[float] | None = None,
        include_stop_str_in_output: bool = True,
    ) -> list[str]:
        """Batched version of agenerate_one -- fans out concurrently, bounded by max_concurrency."""
        temps = temperature if isinstance(temperature, list) else [temperature] * len(messages_lst)
        return await asyncio.gather(
            *(
                self.agenerate_one(msgs, stop, max_completion_tokens, t, include_stop_str_in_output)
                for msgs, t in zip(messages_lst, temps)
            )
        )
