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
import logging
from dataclasses import dataclass

# Deliberately left unconfigured (no handler/level set here): WARNING-level messages get
# Python's built-in "handler of last resort" by default (prints to stderr), which is
# unbuffered regardless of TTY status -- unlike our --log-steps INFO-level logging
# elsewhere, this needs no extra setup to actually surface. See _warn_if_truncating().
_logger = logging.getLogger(__name__)


@dataclass
class ProcessRewardModelConfig:
    model_name: str = "Qwen/Qwen2.5-Math-PRM-7B"
    backend: str = "vllm"  # "vllm" (fast, see GPU-placement caveat above) | "hf" (slow, device-safe)
    device: str = "cuda:0"  # only used by backend="hf"; "vllm" is placed via CUDA_VISIBLE_DEVICES
    aggregation_method: str = "prod"  # "prod" | "min" | "last" -- "prod" matches the paper/its_hub default
    step_separator: str = "\n\n"
    # reward_hub's VllmProcessRewardModel hardcodes LLM(model=model_name, ...) with no
    # max_model_len override, so the engine runs at this PRM's native limit (4096 for
    # Qwen/Qwen2.5-Math-PRM-7B) -- but its .score()'s own tokenizer-truncation defaults to
    # max_input_tokens=8192, a more permissive cap that never gets reconciled with the
    # engine's real one. A long trajectory (step-by-step particle filtering can easily
    # produce one) sails past 4096 tokens, past that mismatched truncation, and crashes the
    # vLLM engine with "decoder prompt longer than the maximum model length". Clamp below
    # 4096 here since max_input_tokens is the one knob reward_hub actually forwards.
    max_input_tokens: int = 4000
    # Caps how many (prompt, response) pairs ascore()'s coalescing (see _run_batch()) will
    # merge into one underlying scoring call. reward_hub's VllmProcessRewardModel hardcodes
    # LLM(model=model_name, ...) with no max_num_seqs/max_num_batched_tokens override, so
    # there's no server-style flag to raise for the PRM the way run_policy_server.sh's
    # --max-num-seqs was -- but that also means vLLM just falls back to its own hardware-aware
    # default for this engine's UsageContext.LLM_CLASS. Resolved directly (EngineArgs(model=
    # "Qwen/Qwen2.5-Math-PRM-7B", gpu_memory_utilization=0.8, tensor_parallel_size=1)
    # .create_engine_config(usage_context=UsageContext.LLM_CLASS)) on this box's H200 GPUs:
    # max_num_seqs=1024, max_num_batched_tokens=16384. Matching max_batch_size to that ceiling
    # rather than an arbitrary smaller number -- vLLM's own scheduler sub-batches within its
    # max_num_batched_tokens budget regardless of how large a list .encode() is handed (that's
    # the whole point of its "automatically batches... considering the memory constraint"
    # behavior), so handing it up to this many pairs at once is safe, not a memory risk on its
    # own. Excess pending requests beyond the cap are never dropped -- they're scored in the
    # very next batch (see _run_batch()'s more_pending re-trigger).
    max_batch_size: int = 1024
    # reward_hub's VllmProcessRewardModel hardcodes LLM(..., gpu_memory_utilization=0.8, ...)
    # with no override in its normal API (kwargs passed to AutoRM.load()/this class aren't
    # forwarded to the LLM() call at all -- same story as tensor_parallel_size, see the
    # GPU-placement caveat above). 0.8 is fine on a GPU dedicated to this process, but this is
    # a shared cluster: fitting the PRM alongside another tenant's job on the same GPU needs a
    # smaller reservation. Applied via a narrow monkeypatch of reward_hub.vllm.reward.LLM in
    # __init__ below (same pattern as _launch_policy_server.py's huggingface_hub.model_info
    # patch) -- only takes effect for backend="vllm"; default of 0.8 exactly matches the
    # previously-hardcoded value, so this is a no-op unless explicitly overridden.
    gpu_memory_utilization: float = 0.8
    # Real runs have produced trajectories around ~16,247 tokens against this PRM's hard
    # 4096-token native context (config.json: max_position_embeddings=4096, rope_scaling=None
    # -- not extensible), a ~4x overage that max_input_tokens above cannot fix on its own since
    # it only controls where reward_hub's own left-truncation cuts, not what actually gets
    # cut. Left-truncation drops the START of the input first -- the question, and any early
    # steps -- which is a real correctness risk on its own (see _warn_if_truncating), but does
    # NOT prevent overflow-driven crashes/degradation once the trajectory is long enough that
    # even the tail alone exceeds the model's window.
    #
    # 0 (default) disables this and preserves current behavior exactly: the full
    # trajectory-so-far is scored every time, matching the reference paper (arXiv:2502.01618)
    # -- which does not discuss context-length limits or windowing at all, so there's no
    # paper-specified answer here; this is our own mitigation for a practical limit the
    # paper's experiments apparently didn't hit as hard (plausibly because this repo
    # deliberately uses a general-purpose policy model, Qwen2.5-1.5B-Instruct, rather than the
    # paper's math-specialized Qwen2.5-Math-*-Instruct -- a general model plausibly writes
    # more verbose steps).
    #
    # N>0 enables windowing: _window_response() walks the response's steps (split on
    # step_separator) backward from the most recent, keeping as many trailing steps as fit
    # under this many tokens (counted with the PRM's own tokenizer, prompt included) -- an
    # adaptive cutoff, not a fixed step count, since step length varies a lot in practice.
    # The most recent step is always kept even if it alone exceeds the budget (nothing to
    # fall back to otherwise). The original prompt (the question) is never windowed or
    # dropped -- judging step correctness without it is closer to noise than signal, since
    # the PRM has nothing to calibrate the current step against. Set below max_input_tokens
    # (e.g. ~3500 against a 4000 cap) to leave headroom for reward_hub's own chat-template +
    # <extra_0> step-marker tokens, which this rough per-string token count doesn't include.
    window_max_tokens: int = 0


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

        if config.backend == "vllm" and config.gpu_memory_utilization != 0.8:
            import reward_hub.vllm.reward as _reward_hub_vllm_module

            _original_LLM = _reward_hub_vllm_module.LLM

            def _llm_with_gpu_memory_utilization(*args, **kwargs):
                # VllmProcessRewardModel.__init__ calls LLM(..., gpu_memory_utilization=0.8, ...)
                # with that kwarg passed explicitly -- functools.partial's bound keywords get
                # overridden by keywords supplied at call time (not the reverse), so a partial
                # here would silently be a no-op. Force the override unconditionally instead.
                kwargs["gpu_memory_utilization"] = config.gpu_memory_utilization
                return _original_LLM(*args, **kwargs)

            _reward_hub_vllm_module.LLM = _llm_with_gpu_memory_utilization

        self._model = AutoRM.load(config.model_name, load_method=config.backend)
        self._backend = config.backend
        if config.backend == "hf":
            # See "The vllm>=0.14.0 pin" docstring section above: reward_hub's HF backend
            # never moves the model off CPU on its own.
            self._model.model = self._model.model.to(config.device)
        self.aggregation_method = config.aggregation_method
        self.step_separator = config.step_separator
        self.max_input_tokens = config.max_input_tokens
        self.max_batch_size = config.max_batch_size
        self.window_max_tokens = config.window_max_tokens
        # Concurrent particle-filtering runs all share this one instance, and the
        # underlying vllm.LLM pooling engine's thread-safety under concurrent .score()
        # calls from multiple threads has never been verified -- see TASK.md's "PRM
        # concurrent-call safety is unverified" gap. self._model_lock below still
        # guarantees only one such call is ever in flight at a time; what changed is
        # that concurrent chains' pending requests now get coalesced into that one call
        # instead of just serialized one-chain-at-a-time (see ascore()/_run_batch()).
        self._pending: list[tuple[str, str, asyncio.Future]] = []
        self._pending_lock = asyncio.Lock()  # guards self._pending list mutation only
        self._model_lock = asyncio.Lock()  # serializes the actual scoring calls

    def _build_messages(self, prompt: str, response: str) -> list[dict]:
        return [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": response},
        ]

    def _window_response(self, prompt: str, response: str) -> str:
        """No-op (returns response unchanged) when window_max_tokens<=0 (default) or the
        PRM's tokenizer isn't available. Otherwise walks response's steps (split on
        step_separator) from most-recent to least-recent, keeping a step only if the running
        total (prompt + kept steps so far, in tokens) stays within window_max_tokens -- the
        most recent step is always kept regardless, so this never returns an empty response.
        See ProcessRewardModelConfig.window_max_tokens's docstring for why prompt itself is
        never trimmed here."""
        if self.window_max_tokens <= 0:
            return response
        tokenizer = getattr(self._model, "tokenizer", None)
        if tokenizer is None:
            return response
        steps = response.split(self.step_separator)
        total = len(tokenizer(prompt).input_ids)
        kept: list[str] = []
        for step in reversed(steps):
            step_tokens = len(tokenizer(step).input_ids)
            if kept and total + step_tokens > self.window_max_tokens:
                break
            kept.append(step)
            total += step_tokens
        kept.reverse()
        return self.step_separator.join(kept)

    def _warn_if_truncating(self, pairs: list[tuple[str, str]]) -> None:
        """reward_hub truncates with truncation_side="left" for this PRM (see
        ProcessRewardModelConfig.max_input_tokens's docstring) -- silently dropping the
        START of the conversation (system prompt + the original question) once a trajectory
        exceeds max_input_tokens, rather than the end. A PRM scoring reasoning steps without
        the actual question is close to noise, not a real correctness signal -- this would
        directly degrade resampling quality without ever raising an exception. Uses the
        PRM's own tokenizer for an accurate count (not an exact replica of reward_hub's full
        chat-template + <extra_0>-step-marker formatting, but close enough to flag real risk
        of truncation, since those additions only ever push the count up, never down).

        Called on the already-windowed pairs (see _score_pairs) -- when window_max_tokens>0,
        the question can no longer be what reward_hub's left-truncation drops (windowing
        never touches prompt), so the message below is phrased differently in that case: the
        risk left over is reward_hub trimming further into the windowed steps themselves, not
        losing the question."""
        tokenizer = getattr(self._model, "tokenizer", None)
        if tokenizer is None:
            return
        for prompt, response in pairs:
            n_tokens = len(tokenizer(prompt + response).input_ids)
            if n_tokens > self.max_input_tokens:
                if self.window_max_tokens > 0:
                    _logger.warning(
                        "PRM input ~%d tokens still exceeds max_input_tokens=%d after "
                        "windowing to window_max_tokens=%d -- question is preserved "
                        "(windowing never drops it), but reward_hub's own left-truncation "
                        "may still cut into the windowed steps themselves. question=%r...",
                        n_tokens,
                        self.max_input_tokens,
                        self.window_max_tokens,
                        prompt[:80],
                    )
                else:
                    _logger.warning(
                        "PRM input ~%d tokens exceeds max_input_tokens=%d -- reward_hub will "
                        "left-truncate this trajectory, likely dropping the question before "
                        "the PRM ever sees it. question=%r...",
                        n_tokens,
                        self.max_input_tokens,
                        prompt[:80],
                    )

    def _score_pairs(self, pairs: list[tuple[str, str]]) -> list[float]:
        """Synchronous scoring of a batch of (prompt, response) pairs. Prompts need not be
        identical across the batch -- this is what lets concurrent chains from DIFFERENT
        problems get coalesced into one underlying call (see ascore())."""
        pairs = [(p, self._window_response(p, r)) for p, r in pairs]
        self._warn_if_truncating(pairs)
        messages = [self._build_messages(p, r) for p, r in pairs]
        # reward_hub's two backends spell the step-separator kwarg differently:
        # HuggingFaceProcessRewardModel.score(..., step_separator=...) vs
        # VllmProcessRewardModel.score(..., step_sep=...).
        step_sep_kwarg = {"step_sep" if self._backend == "vllm" else "step_separator": self.step_separator}
        return self._model.score(
            messages,
            aggregation_method=self.aggregation_method,
            return_full_prm_result=False,
            max_input_tokens=self.max_input_tokens,
            **step_sep_kwarg,
        )

    def score(self, prompt: str, responses: list[str]) -> list[float]:
        """Synchronous scoring of a batch of full-trajectory-so-far responses sharing one
        prompt. Bypasses coalescing -- use ascore() from async code."""
        return self._score_pairs([(prompt, r) for r in responses])

    async def _run_batch(self) -> None:
        """Merges whatever's currently pending into one _score_pairs() call, then hands
        each caller its slice of the results.

        The sleep(0) below is a single cooperative yield: it lets sibling ascore() calls
        that are already scheduled on the event loop (e.g. every chain in the same
        asyncio.gather wave) enqueue into THIS batch before it gets snapshotted, instead of
        each starting its own. Stragglers that arrive after the snapshot just form the next
        batch -- never lost, never re-ordered, no request left unscored.

        self._model_lock (held only around the actual scoring call, not the snapshot) is
        what keeps two batches' scoring calls from ever overlapping: a second _run_batch can
        drain self._pending and start assembling its batch immediately, but it will block on
        this lock until the first batch's call finishes, preserving the original
        one-call-at-a-time guarantee while still coalescing eagerly.

        Only takes up to self.max_batch_size pending pairs; anything beyond that stays in
        self._pending and this method re-schedules itself to pick it up as the next batch,
        so nothing waits indefinitely and nothing is ever dropped."""
        await asyncio.sleep(0)
        async with self._pending_lock:
            batch = self._pending[: self.max_batch_size]
            self._pending = self._pending[self.max_batch_size :]
            more_pending = bool(self._pending)
        if not batch:
            return
        pairs = [(p, r) for p, r, _ in batch]
        async with self._model_lock:
            scores = await asyncio.to_thread(self._score_pairs, pairs)
        for (_, _, fut), s in zip(batch, scores):
            fut.set_result(s)
        if more_pending:
            asyncio.create_task(self._run_batch())

    async def ascore(self, prompt: str, responses: list[str]) -> list[float]:
        """Enqueues (prompt, response) pairs to be scored and awaits their results. Runs the
        (blocking) forward pass in a thread so it doesn't stall the event loop that's
        concurrently driving policy-LM HTTP calls. Concurrent chains -- even from different
        problems, with different prompts -- get coalesced into a single underlying scoring
        call when their requests are pending at the same time; see _run_batch()."""
        loop = asyncio.get_running_loop()
        futures = [loop.create_future() for _ in responses]
        async with self._pending_lock:
            is_first = not self._pending
            self._pending.extend((prompt, r, fut) for r, fut in zip(responses, futures))
        if is_first:
            asyncio.create_task(self._run_batch())
        return list(await asyncio.gather(*futures))
