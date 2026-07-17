"""Step-chunked decoding, ported from its_hub's `StepGeneration`
(its_hub/core/lms/step_generation.py) onto `StepLanguageModel` (language_model.py).

Particle filtering needs to interrupt generation every "step" (by default, every
paragraph -- a `step_token="\\n\\n"`) so it can score and resample particles between
steps rather than only at the very end. This class owns exactly that: given the steps
generated so far, ask the LM for one more chunk, and report whether the particle should
stop (hit `stop_token`, e.g. `\\boxed`, or exhausted `max_steps`).

Trimmed relative to the its_hub original: no `tool_choice`/`tools` passthrough and no
`temperature_switch` (both irrelevant for plain math step generation), and it targets our
own `StepLanguageModel.agenerate` instead of its_hub's `AbstractLanguageModel`.
"""

from dataclasses import dataclass

from language_model import ChatMessage, ContextLengthExceeded, StepLanguageModel


def _rstrip_iff_entire(s: str, suffix: str) -> str:
    return s[: -len(suffix)] if s.endswith(suffix) else s


@dataclass
class StepGeneration:
    max_steps: int
    step_token: str  # e.g. "\n\n" -- boundary the LM is asked to stop at between steps
    stop_token: str | None = None  # e.g. r"\boxed" -- signals the trajectory is done
    temperature: float = 0.8
    include_stop_str_in_output: bool = False
    # No cap on a single step's length existed anywhere before this: aforward/aforward_batch
    # never passed max_completion_tokens to the LM, so a single step relied purely on the
    # model choosing to emit step_token ("\n\n") on its own. Confirmed directly against a real
    # run: one step degenerated into a ~15,000-32,000 character repeated-digit loop, burning
    # the whole trajectory's effective token budget while --max-steps only ticked down by 1 --
    # max_steps counts STEPS, not tokens, so nothing else catches this. None (default) keeps
    # prior behavior exactly; set to a couple hundred (clean, non-degenerate steps observed in
    # practice run ~20-90 tokens) to bound the damage a single runaway step can do.
    max_completion_tokens: int | None = None

    def post_process(self, steps: list[str], stopped: bool) -> str:
        """Join steps into the assistant-message text sent back to the LM as context."""
        if self.include_stop_str_in_output:
            if stopped and self.stop_token is not None and steps:
                steps = [*steps[:-1], _rstrip_iff_entire(steps[-1], self.stop_token)]
            return "".join(steps)
        response = self.step_token.join(steps)
        if not stopped:
            response += self.step_token
        return response

    def _build_messages(self, prompt: str, steps_so_far: list[str]) -> list[ChatMessage]:
        messages: list[ChatMessage] = [{"role": "user", "content": prompt}]
        if steps_so_far:
            messages.append(
                {"role": "assistant", "content": self.post_process(steps_so_far, stopped=False)}
            )
        return messages

    def _is_stopped(self, steps_so_far: list[str], next_step: str) -> bool:
        stopped = len(steps_so_far) >= self.max_steps
        if self.stop_token:
            stopped = stopped or self.stop_token in next_step
        return stopped

    async def aforward(
        self, lm: StepLanguageModel, prompt: str, steps_so_far: list[str]
    ) -> tuple[str, bool]:
        """Generate one more step for a single particle."""
        messages = self._build_messages(prompt, steps_so_far)
        next_step = await lm.agenerate_one(
            messages,
            stop=self.step_token,
            max_completion_tokens=self.max_completion_tokens,
            temperature=self.temperature,
            include_stop_str_in_output=self.include_stop_str_in_output,
        )
        return next_step, self._is_stopped(steps_so_far, next_step)

    async def aforward_batch(
        self, lm: StepLanguageModel, prompt: str, steps_so_far_lst: list[list[str]]
    ) -> list[tuple[str, bool]]:
        """Generate one more step for a batch of particles sharing the same prompt.

        `return_exceptions=True`: a particle whose accumulated steps-so-far already overflow
        the server's context window (ContextLengthExceeded) is forced to stop with no
        additional text, instead of that one particle's overflow crashing the whole batch (and
        thus the whole run) via asyncio.gather. Any other exception is a real failure and is
        re-raised.
        """
        messages_lst = [self._build_messages(prompt, steps) for steps in steps_so_far_lst]
        next_steps = await lm.agenerate(
            messages_lst,
            stop=self.step_token,
            max_completion_tokens=self.max_completion_tokens,
            temperature=self.temperature,
            include_stop_str_in_output=self.include_stop_str_in_output,
            return_exceptions=True,
        )
        results = []
        for next_step, steps_so_far in zip(next_steps, steps_so_far_lst):
            if isinstance(next_step, ContextLengthExceeded):
                results.append(("", True))
            elif isinstance(next_step, BaseException):
                raise next_step
            else:
                results.append((next_step, self._is_stopped(steps_so_far, next_step)))
        return results
