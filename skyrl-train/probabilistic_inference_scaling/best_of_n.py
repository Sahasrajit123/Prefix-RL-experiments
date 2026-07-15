"""Best-of-N: the "naive" baseline particle filtering is compared against in "Sample,
Don't Search" (README.md, Figure 2/3) -- sample N full completions independently
(no step-by-step interruption/resampling), then pick one.

Deliberately shares the exact same ProcessRewardModel instance/config as ParticleFiltering
when used from run_benchmark.py: the only thing that differs between the two methods is
*when* the PRM's signal gets used to prune -- once, at the very end (Best-of-N) vs. after
every step (particle filtering). Scoring a full completion goes through the same
ProcessRewardModel.ascore() as a particle's trajectory-so-far (reward_model.py), since
reward_hub's PRM splits on step_separator internally regardless of how the text was
produced -- no special-casing needed here.
"""

import asyncio
from dataclasses import dataclass
from enum import Enum

from language_model import StepLanguageModel
from reward_model import ProcessRewardModel
from voting import majority_index


class SelectionMethod(Enum):
    PRM = "prm"  # Best-of-N proper: pick whichever completion the PRM scores highest
    MAJORITY = "majority"  # self-consistency: pick the modal \boxed{} answer, PRM score unused for selection


@dataclass
class BestOfNResult:
    responses: list[str]
    scores: list[float]
    selected_index: int

    @property
    def the_one(self) -> str:
        return self.responses[self.selected_index]


class BestOfN:
    def __init__(
        self,
        prm: ProcessRewardModel,
        selection: str | SelectionMethod = SelectionMethod.PRM,
        max_tokens: int = 4096,
        temperature: float = 0.8,
    ):
        self.prm = prm
        self.selection = SelectionMethod(selection)
        self.max_tokens = max_tokens
        self.temperature = temperature

    async def ainfer(
        self, lm: StepLanguageModel, prompt: str, budget: int, return_response_only: bool = True
    ) -> str | BestOfNResult:
        messages = [{"role": "user", "content": prompt}]
        responses = await lm.agenerate(
            [messages] * budget,
            stop=None,
            max_completion_tokens=self.max_tokens,
            temperature=self.temperature,
            include_stop_str_in_output=True,
        )
        # One batched call scoring all N completions, same as a single particle-filtering
        # propagate step scoring all active particles at once (reward_model.py).
        scores = await self.prm.ascore(prompt, responses)

        if self.selection == SelectionMethod.PRM:
            selected_index = max(range(len(responses)), key=lambda i: scores[i])
        else:
            selected_index = majority_index(responses)

        result = BestOfNResult(responses=responses, scores=scores, selected_index=selected_index)
        return result.the_one if return_response_only else result

    def infer(self, lm: StepLanguageModel, prompt: str, budget: int, return_response_only: bool = True):
        return asyncio.run(self.ainfer(lm, prompt, budget, return_response_only))
