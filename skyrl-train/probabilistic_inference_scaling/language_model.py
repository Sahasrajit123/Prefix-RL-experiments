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

from pathlib import Path
import sys

parent_dir = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(parent_dir))

from skyrl_train.inference_engines.remote_inference_engine import RemoteInferenceEngine

ChatMessage = dict  # {"role": "user" | "assistant", "content": str}

# Substrings vLLM's OpenAI-compatible server uses in its error message when the
# rendered prompt (system + user + steps-so-far) alone already exceeds --max-model-len --
# distinct from a generation running out of *output* budget (max_completion_tokens).
_CONTEXT_LENGTH_ERROR_MARKERS = ("maximum context length", "reduce the length")


class ContextLengthExceeded(RuntimeError):
    """Raised instead of a generic RuntimeError when the input (not output) already
    overflows the server's context window -- e.g. a particle whose accumulated steps-so-far
    got too long. Callers that can degrade gracefully (StepGeneration.aforward_batch, which
    can just treat the particle as stopped) should catch this specifically rather than the
    plain RuntimeError other chat_completion failures raise."""


@dataclass
class StepLMConfig:
    endpoint: str  # host:port of a running vLLM server, e.g. "127.0.0.1:8001"
    model_name: str
    system_prompt: str | None = None
    # Caps concurrent HTTP requests to the policy server, globally across every problem and
    # chain sharing this one StepLanguageModel instance. 256 matches run_policy_server.sh's
    # --max-num-seqs 256 -- the server's own concurrent-sequence cap. The old default of 64
    # silently throttled generation well below what the server can actually handle: a single
    # particle-filtering problem at --budget 128 alone already wants 128 concurrent
    # generations per step, 2x the old cap, before even considering multiple concurrent
    # problems -- so real generation parallelism was capped here, not by the server or the
    # PRM, regardless of how high --concurrency/--budget were set.
    max_concurrency: int = 256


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
            error = response["error"]
            error_message = str(error.get("message", error)) if isinstance(error, dict) else str(error)
            if any(marker in error_message for marker in _CONTEXT_LENGTH_ERROR_MARKERS):
                raise ContextLengthExceeded(error_message)
            raise RuntimeError(f"chat_completion failed: {response['error']}")
        return response["choices"][0]["message"]["content"] or ""

    async def agenerate(
        self,
        messages_lst: list[list[ChatMessage]],
        stop: str | None = None,
        max_completion_tokens: int | None = None,
        temperature: float | list[float] | None = None,
        include_stop_str_in_output: bool = True,
        return_exceptions: bool = False,
    ) -> list[str]:
        """Batched version of agenerate_one -- fans out concurrently, bounded by max_concurrency.

        `return_exceptions=True` (used by StepGeneration.aforward_batch, which can degrade a
        single ContextLengthExceeded into a forced stop for that one particle) puts any raised
        exception in its corresponding slot instead of letting one failure cancel every sibling
        request via asyncio.gather -- callers that pass this must check each element themselves.
        """
        temps = temperature if isinstance(temperature, list) else [temperature] * len(messages_lst)
        return await asyncio.gather(
            *(
                self.agenerate_one(msgs, stop, max_completion_tokens, t, include_stop_str_in_output)
                for msgs, t in zip(messages_lst, temps)
            ),
            return_exceptions=return_exceptions,
        )
