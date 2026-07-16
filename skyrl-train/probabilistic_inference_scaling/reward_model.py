"""Process reward model (PRM) scoring, via the `reward_hub` package.

its_hub's own particle-filtering example (its_hub/core/reward_models/local_vllm_prm.py)
scores partial trajectories with `reward_hub.vllm.reward.VllmProcessRewardModel`
(`AutoRM.load(model_name, load_method="vllm")`) -- same package, same default model
(Qwen/Qwen2.5-Math-PRM-7B), same scoring math (see reward_hub/vllm/reward.py:
`<extra_0>`-separated steps, `pooling_task="token_classify"`, product-aggregated across
steps). We default to that too, for the same speed reason its_hub does.

## The vllm>=0.14.0 pin -- verified NOT a real requirement here

`reward_hub`'s `[vllm]` extra declares `vllm>=0.14.0`, which looks like a conflict with
this repo's pinned `vllm==0.13.0` (pyproject.toml) -- installing `reward_hub[vllm]` would
have pip/uv try to upgrade vllm out from under the policy server and the trainer.

But that pin only fires if you request the `[vllm]` *extra*. Plain `reward_hub` (no
extras) declares no vllm dependency at all, and Python doesn't check an unrequested
extra's version constraint at import time -- so `reward_hub.vllm.reward` imports and runs
against whatever `vllm` is already on the path, version pin or not. Verified directly
against this repo's vllm==0.13.0: `Qwen2ForProcessRewardModel` is already a registered
pooling-model architecture (vllm/model_executor/models/qwen2_rm.py, `default_pooling_type
("STEP")`, dispatches `token_classify`) and `LLM.encode(..., pooling_task="token_classify")`
-- exactly what `VllmProcessRewardModel.score()` calls -- already exists. A live run
against `Qwen/Qwen2.5-Math-PRM-7B` produced a real, in-range PRM score
(`Supported tasks: ['token_classify']` -> `SCORE RESULT: [0.84...]`). The `>=0.14.0` floor
in reward_hub's metadata is what they built/tested against, not a hard runtime requirement
-- so **install with `uv pip install reward_hub` (no `[vllm]` extra)** and this repo's
existing vllm==0.13.0 is enough. Do not `pip install reward_hub[vllm]` -- that extra's
resolver will try to bump vllm project-wide.

`load_method="hf"` (see `ProcessRewardModelConfig.backend`) is kept as a fallback: no vllm
involvement at all (useful if you want the PRM on a box without a vllm install, or if a
future reward_hub release changes the vllm backend's actual API surface). One bug it works
around: reward_hub's HF backend (reward_hub/hf/reward.py::HuggingFaceProcessRewardModel)
loads the model with `AutoModel.from_pretrained(...)` and never calls `.to(device)` -- it
silently runs on CPU. `ProcessRewardModel.__init__` moves the underlying module to
`config.device` itself when `backend="hf"`.

## GPU placement gotcha (vllm backend only)

`VllmProcessRewardModel.__init__` hardcodes `LLM(model=..., tensor_parallel_size=1)` with
no `distributed_executor_backend`/frontend-multiprocessing knobs exposed, so the only way
to pin it to a specific GPU is the `CUDA_VISIBLE_DEVICES` env var for the whole process
(same as any other vLLM `LLM()` instantiation). This repo has a documented, pre-existing
compatibility issue exactly here: vLLM 0.13+'s V1 engine spawns a multiprocess engine-core
that can lose CUDA context when `CUDA_VISIBLE_DEVICES` is set on the parent process (see
`tests/gpu/utils.py`, ~line 502 -- their fix is `--distributed-executor-backend ray` +
`--disable-frontend-multiprocessing`, neither of which `reward_hub`'s hardcoded `LLM(...)`
call exposes). Confirmed the same failure mode here: `CUDA_VISIBLE_DEVICES=1 python
-c "...VllmProcessRewardModel(...)..."` raised `RuntimeError: CUDA driver initialization
failed`; leaving `CUDA_VISIBLE_DEVICES` unset (engine picks the first visible GPU) worked.
If you need the PRM pinned to a non-default GPU on a box that hits this, use
`backend="hf"` instead -- `.to(device)` has no multiprocessing involved and isn't affected.

Install: `uv pip install reward_hub` (no extras).
"""

import asyncio
from dataclasses import dataclass


@dataclass
class ProcessRewardModelConfig:
    model_name: str = "Qwen/Qwen2.5-Math-PRM-7B"
    backend: str = "vllm"  # "vllm" (fast, see GPU-placement caveat above) | "hf" (slow, device-safe)
    device: str = "cuda:0"  # only used by backend="hf"; "vllm" is placed via CUDA_VISIBLE_DEVICES
    aggregation_method: str = "prod"  # "prod" | "min" | "last" -- "prod" matches the paper/its_hub default
    step_separator: str = "\n\n"


class ProcessRewardModel:
    """Scores partial reasoning trajectories step-by-step. `ascore` returns one aggregated
    score per response, in [0, 1] -- ParticleGibbs turns that into a log-weight via
    inverse-sigmoid (see particle_filtering.py)."""

    def __init__(self, config: ProcessRewardModelConfig):
        try:
            from reward_hub import AutoRM
        except ImportError as e:
            raise ImportError(
                "reward_hub is required for PRM scoring. Install with `uv pip install "
                "reward_hub` (no extras -- see this module's docstring)."
            ) from e

        self._model = AutoRM.load(config.model_name, load_method=config.backend)
        self._backend = config.backend
        if config.backend == "hf":
            # See "The vllm>=0.14.0 pin" docstring section above: reward_hub's HF backend
            # never moves the model off CPU on its own.
            self._model.model = self._model.model.to(config.device)
        self.aggregation_method = config.aggregation_method
        self.step_separator = config.step_separator
        # Concurrent particle-filtering runs all share this one instance, but the
        # underlying vllm.LLM pooling engine's thread-safety under concurrent .score()
        # calls from multiple threads (via ascore's asyncio.to_thread) has never been
        # verified -- serialize to rule it out as a source of corrupted/misaligned
        # batches (see TASK.md's "PRM concurrent-call safety is unverified" gap).
        self._lock = asyncio.Lock()

    def _build_messages(self, prompt: str, response: str) -> list[dict]:
        return [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": response},
        ]

    def score(self, prompt: str, responses: list[str]) -> list[float]:
        """Synchronous scoring of a batch of full-trajectory-so-far responses."""
        messages = [self._build_messages(prompt, r) for r in responses]
        # reward_hub's two backends spell the step-separator kwarg differently:
        # HuggingFaceProcessRewardModel.score(..., step_separator=...) vs
        # VllmProcessRewardModel.score(..., step_sep=...).
        step_sep_kwarg = {"step_sep" if self._backend == "vllm" else "step_separator": self.step_separator}
        return self._model.score(
            messages,
            aggregation_method=self.aggregation_method,
            return_full_prm_result=False,
            **step_sep_kwarg,
        )

    async def ascore(self, prompt: str, responses: list[str]) -> list[float]:
        """Runs the (blocking) forward pass in a thread so it doesn't stall the event loop
        that's concurrently driving policy-LM HTTP calls. Serialized via self._lock so
        concurrent particle-filtering chains never call the shared vllm.LLM instance at
        the same time."""
        async with self._lock:
            return await asyncio.to_thread(self.score, prompt, responses)
