"""Particle-based Monte Carlo inference-time scaling.

Ported from its_hub's `ParticleGibbs`/`ParticleFiltering`/`EntropicParticleFiltering`
(its_hub/core/algorithms/particle_gibbs.py) -- the reference implementation behind
"Rollout Roulette: A Probabilistic Inference Approach to Inference-Time Scaling of LLMs
using Particle-Based Monte Carlo Methods" (Puri et al., arXiv:2502.01618,
https://probabilistic-inference-scaling.github.io/). See README.md for the full attribution
and what changed in this port (including a note on a differently-titled, unrelated paper
this was previously mis-cited as).

The core idea (why this beats best-of-N / beam search under an imperfect reward model):
treat the reasoning trace as a state-space model and use sequential Monte Carlo to track
its TYPICAL set, rather than argmax-ing a possibly-miscalibrated reward at every step
(which is what beam search does, and what makes it exploit PRM blind spots). Concretely:

  1. Run N particles forward one "step" at a time (StepGeneration -- e.g. one paragraph,
     up to the next "\\n\\n").
  2. After each step, score every particle's trajectory-so-far with the PRM and convert
     the score to a log-weight (inverse-sigmoid of the PRM's probability output).
  3. Resample N particles with replacement, probability proportional to weight
     (softmax of the log-weights) -- this is the "filtering" step: particles that the PRM
     likes get duplicated, particles it doesn't get pruned, but nothing is deterministically
     discarded the way beam search's hard top-k cutoff would.
  4. Repeat until every particle has emitted `stop_token` (e.g. `\\boxed`) or hit `max_steps`.
  5. Return either the highest-weight particle (argmax) or one particle sampled
     proportional to weight.

`ParticleFiltering` is `num_iterations=1`. `ParticleGibbs` (`num_iterations > 1`) is the
generalization where each iteration conditions on a reference particle carried over from
the previous iteration (classic particle Gibbs) -- included here because it's a thin
wrapper around the same propagate/resample loop, not because this port depends on it.
"""

import copy
import random
from dataclasses import dataclass, field
from enum import Enum

import numpy as np

from language_model import StepLanguageModel
from reward_model import ProcessRewardModel
from step_generation import StepGeneration


@dataclass
class Particle:
    steps: list[str]
    is_stopped: bool
    partial_log_weights: list[float] = field(default_factory=list)

    @property
    def log_weight(self) -> float:
        return self.partial_log_weights[-1] if self.partial_log_weights else 0.0

    def deepcopy(self) -> "Particle":
        return Particle(
            steps=copy.deepcopy(self.steps),
            is_stopped=self.is_stopped,
            partial_log_weights=copy.deepcopy(self.partial_log_weights),
        )


@dataclass
class ParticleGibbsResult:
    responses_lst: list[list[str]]
    log_weights_lst: list[list[float]]
    ref_indices_lst: list[list[int]]
    selected_index: int
    steps_used_lst: list[list[int]]

    @property
    def the_one(self) -> str:
        return self.responses_lst[-1][self.selected_index]


@dataclass
class ParticleFilteringResult:
    responses: list[str]
    log_weights: list[float]
    selected_index: int
    steps_used: list[int]

    @property
    def the_one(self) -> str:
        return self.responses[self.selected_index]


def _inv_sigmoid(x: float) -> float:
    x = np.clip(x, 1e-7, 1 - 1e-7)
    return float(np.log(x / (1 - x)))


def _softmax(x) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    shifted = x - np.max(x)
    return np.exp(shifted) / np.sum(np.exp(shifted))


class SelectionMethod(Enum):
    SAMPLE = "sample"
    ARGMAX = "argmax"


class ResamplingMethod(Enum):
    SYSTEMATIC = "systematic"
    MULTINOMIAL = "multinomial"


class TemperatureMethod(Enum):
    ESS = "ess"
    ENTROPY = "entropy"
    BASE = "base"


class ParticleGibbs:
    """Particle-based Monte Carlo methods for inference-time scaling.

    - Particle Filtering (PF): num_iterations = 1
    - Entropic Particle Filtering (ePF): num_iterations = 1, does_entropic_annealing = True
    - Particle Gibbs (PG): num_iterations > 1
    """

    def __init__(
        self,
        sg: StepGeneration,
        prm: ProcessRewardModel,
        num_iterations: int = 1,
        final_response_selection: str | SelectionMethod = SelectionMethod.ARGMAX,
        num_ref_particles: int = 1,
        does_entropic_annealing: bool = False,
        ess_threshold: float = 0.5,
        early_phase: float = 0.5,
        resampling_method: str | ResamplingMethod = ResamplingMethod.MULTINOMIAL,
        temperature_method: str | TemperatureMethod = TemperatureMethod.ESS,
    ):
        self.sg = sg
        self.prm = prm
        self.num_iterations = num_iterations
        self.final_response_selection = SelectionMethod(final_response_selection)
        self.num_ref_particles = num_ref_particles
        self.does_entropic_annealing = does_entropic_annealing
        self.ess_threshold = ess_threshold
        self.max_steps = sg.max_steps
        self.early_phase = early_phase
        self.resampling_method = ResamplingMethod(resampling_method)
        self.temperature_method = TemperatureMethod(temperature_method)

    async def _apropagate(
        self, lm: StepLanguageModel, particles: list[Particle], prompt: str
    ) -> list[Particle]:
        """Advance every non-stopped particle by one step, then score+weight it."""
        active = [p for p in particles if not p.is_stopped]
        if not active:
            return particles

        results = await self.sg.aforward_batch(lm, prompt, [p.steps for p in active])
        assert len(results) == len(active), (
            f"aforward_batch returned {len(results)} results for {len(active)} active particles"
        )
        for p, (next_step, is_stopped) in zip(active, results):
            p.steps.append(next_step)
            p.is_stopped = is_stopped

        scores = await self.prm.ascore(
            prompt, [self.sg.post_process(p.steps, stopped=True) for p in active]
        )
        assert len(scores) == len(active), (
            f"prm.ascore returned {len(scores)} scores for {len(active)} active particles"
        )
        for p, score in zip(active, scores):
            p.partial_log_weights.append(_inv_sigmoid(score))

        return particles

    def _entropy_n(self, probabilities: np.ndarray) -> float:
        p = np.clip(probabilities, 1e-7, 1 - 1e-7)
        entropy = float(np.sum(-p * np.log(p)))
        if len(p) > 2 and np.log(len(p)) > 0:
            return entropy / np.log(len(p))
        return entropy

    def _effective_sample_size(self, probabilities: np.ndarray) -> float:
        p = np.clip(probabilities, 1e-7, 1 - 1e-7)
        return float(1 / np.sum(p**2))

    def _temperature_base(self, value_max: float, progress: float) -> float:
        return max(1.0, value_max - progress)

    def _temperature_entropy(self, entropy_n: float, progress: float) -> float:
        beta = entropy_n + (1 - entropy_n) * progress
        return max(1.0, 1 / beta)

    def _temperature_ess(self, ess_ratio: float, progress: float) -> float:
        if ess_ratio <= 0:
            return 1.0
        return max(1.0, (1.0 / ess_ratio) * (1 - progress))

    def _temperature_annealing(
        self, probabilities: np.ndarray, current_step: int, num_particles: int
    ) -> float:
        """Softens the resampling distribution (temperature > 1) early on, when few
        particles are carrying almost all the weight (low ESS) -- prevents premature
        collapse to a handful of trajectories before the PRM has seen enough of the
        reasoning to trust its signal."""
        if num_particles <= 1:
            return 1.0
        progress = current_step / self.max_steps
        ess_ratio = self._effective_sample_size(probabilities) / num_particles
        if ess_ratio >= self.ess_threshold or progress >= self.early_phase:
            return 1.0
        match self.temperature_method:
            case TemperatureMethod.ESS:
                return self._temperature_ess(ess_ratio, progress)
            case TemperatureMethod.ENTROPY:
                return self._temperature_entropy(self._entropy_n(probabilities), progress)
            case TemperatureMethod.BASE:
                return self._temperature_base(2.0, progress)

    def _resampling_systematic(
        self, particles: list[Particle], probabilities: np.ndarray, num_particles: int
    ) -> list[Particle]:
        positions = (np.arange(num_particles) + np.random.uniform(0, 1)) / num_particles
        cumulative = np.cumsum(probabilities)
        indices, i, j = np.zeros(num_particles, dtype=int), 0, 0
        while i < num_particles:
            if positions[i] < cumulative[j]:
                indices[i], i = j, i + 1
            else:
                j += 1
        return [particles[k] for k in indices]

    def _resampling_multinomial(
        self, particles: list[Particle], probabilities, num_particles: int
    ) -> list[Particle]:
        return random.choices(particles, weights=probabilities, k=num_particles)

    def _resampling(
        self, particles: list[Particle], probabilities, num_particles: int
    ) -> list[Particle]:
        if self.resampling_method == ResamplingMethod.SYSTEMATIC:
            return self._resampling_systematic(particles, probabilities, num_particles)
        return self._resampling_multinomial(particles, probabilities, num_particles)

    async def ainfer(
        self,
        lm: StepLanguageModel,
        prompt: str,
        budget: int,
        return_response_only: bool = True,
    ) -> str | ParticleGibbsResult:
        assert budget % self.num_iterations == 0, "budget must be divisible by num_iterations"
        num_particles = budget // self.num_iterations

        ref_particles: list[Particle] = []
        responses_lst, log_weights_lst, ref_indices_lst, steps_used_lst = [], [], [], []

        for _ in range(self.num_iterations):
            num_free = num_particles - len(ref_particles)
            particles = [
                Particle(steps=[], is_stopped=False) for _ in range(num_free)
            ] + ref_particles

            current_step = 0
            while not all(p.is_stopped for p in particles):
                particles = await self._apropagate(lm, particles, prompt)
                current_step += 1

                log_weights = [
                    p.log_weight if p.is_stopped else p.partial_log_weights[current_step - 1]
                    for p in particles
                ]
                probabilities = _softmax(log_weights)

                if self.does_entropic_annealing:
                    temperature = self._temperature_annealing(probabilities, current_step, num_free)
                    probabilities = _softmax(np.array(log_weights) / temperature)

                resampled = self._resampling(particles, probabilities, num_free)
                resampled = [p.deepcopy() for p in resampled]

                # A resampled particle may be a reference particle with more steps than
                # `current_step` (it already ran ahead in a prior iteration) -- truncate it
                # back to the current step so every particle stays in lockstep.
                for p in resampled:
                    if len(p.steps) > current_step:
                        p.steps = p.steps[:current_step]
                        p.partial_log_weights = p.partial_log_weights[:current_step]
                        p.is_stopped = False

                particles = resampled + ref_particles

            log_weights = [p.log_weight for p in particles]
            probabilities = _softmax(log_weights)
            ref_indices = random.choices(
                range(len(particles)), weights=probabilities, k=self.num_ref_particles
            )
            ref_particles = [particles[i] for i in ref_indices]

            responses_lst.append(
                [self.sg.post_process(p.steps, stopped=True) for p in particles]
            )
            log_weights_lst.append(log_weights)
            ref_indices_lst.append(ref_indices)
            steps_used_lst.append([len(p.steps) for p in particles])

        match self.final_response_selection:
            case SelectionMethod.SAMPLE:
                selected_index = random.choices(range(len(particles)), weights=probabilities, k=1)[0]
            case SelectionMethod.ARGMAX:
                selected_index = int(np.argmax(log_weights))

        result = ParticleGibbsResult(
            responses_lst=responses_lst,
            log_weights_lst=log_weights_lst,
            ref_indices_lst=ref_indices_lst,
            selected_index=selected_index,
            steps_used_lst=steps_used_lst,
        )
        return result.the_one if return_response_only else result

    def infer(self, lm: StepLanguageModel, prompt: str, budget: int, return_response_only: bool = True):
        import asyncio

        return asyncio.run(self.ainfer(lm, prompt, budget, return_response_only))


class ParticleFiltering(ParticleGibbs):
    """Particle filtering: particle Gibbs with num_iterations=1, no reference particles."""

    def __init__(
        self,
        sg: StepGeneration,
        prm: ProcessRewardModel,
        final_response_selection: str | SelectionMethod = SelectionMethod.ARGMAX,
        resampling_method: str | ResamplingMethod = ResamplingMethod.MULTINOMIAL,
    ):
        super().__init__(
            sg=sg,
            prm=prm,
            num_iterations=1,
            final_response_selection=final_response_selection,
            num_ref_particles=0,
            does_entropic_annealing=False,
            resampling_method=resampling_method,
        )

    async def ainfer(
        self, lm: StepLanguageModel, prompt: str, budget: int, return_response_only: bool = True
    ) -> str | ParticleFilteringResult:
        result: ParticleGibbsResult = await super().ainfer(lm, prompt, budget, return_response_only=False)
        flattened = ParticleFilteringResult(
            responses=result.responses_lst[0],
            log_weights=result.log_weights_lst[0],
            selected_index=result.selected_index,
            steps_used=result.steps_used_lst[0],
        )
        return flattened.the_one if return_response_only else flattened


class EntropicParticleFiltering(ParticleGibbs):
    """Particle filtering with entropic annealing: softens resampling early on when
    effective sample size is low, trading off some greediness for trajectory diversity."""

    def __init__(
        self,
        sg: StepGeneration,
        prm: ProcessRewardModel,
        final_response_selection: str | SelectionMethod = SelectionMethod.ARGMAX,
        resampling_method: str | ResamplingMethod = ResamplingMethod.SYSTEMATIC,
        temperature_method: str | TemperatureMethod = TemperatureMethod.ESS,
        ess_threshold: float = 0.5,
        early_phase: float = 0.5,
    ):
        super().__init__(
            sg=sg,
            prm=prm,
            num_iterations=1,
            final_response_selection=final_response_selection,
            num_ref_particles=0,
            does_entropic_annealing=True,
            ess_threshold=ess_threshold,
            early_phase=early_phase,
            resampling_method=resampling_method,
            temperature_method=temperature_method,
        )

    async def ainfer(
        self, lm: StepLanguageModel, prompt: str, budget: int, return_response_only: bool = True
    ) -> str | ParticleFilteringResult:
        result: ParticleGibbsResult = await super().ainfer(lm, prompt, budget, return_response_only=False)
        flattened = ParticleFilteringResult(
            responses=result.responses_lst[0],
            log_weights=result.log_weights_lst[0],
            selected_index=result.selected_index,
            steps_used=result.steps_used_lst[0],
        )
        return flattened.the_one if return_response_only else flattened
