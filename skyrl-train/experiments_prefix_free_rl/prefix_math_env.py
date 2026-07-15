"""
skyrl_gym/envs/prefix_math/env.py

Single-turn math env. Essentially the gsm8k env with ONE change that matters:

    the verifier scores  prefix_text + completion,  not completion alone.

With 40-80% cuts the \boxed{} is virtually always in the completion, so this rarely
fires -- but when a cut lands late in a trace where the model has already committed to
an answer, scoring the completion alone silently returns 0 and poisons the advantages.
"""
from typing import Any
from skyrl_gym.envs.base_text_env import BaseTextEnv, BaseTextEnvStepOutput
# `common` (experiments_prefix_free_rl/common.py) is made importable via PYTHONPATH, set by
# run_prefixrl.sh (SKYRL_PYTHONPATH_EXPORT=true + PYTHONPATH including experiments_prefix_free_rl/,
# explicitly forwarded into Ray's runtime env) -- NOT a relative sys.path hack. This file gets
# copied to skyrl_gym/envs/prefix_math/env.py, a different repo entirely (skyrl-gym, not
# skyrl-train), so no relative path from __file__ can reach common.py reliably.
from common import is_correct


class PrefixMathEnv(BaseTextEnv):
    def __init__(self, env_config=None, extras: dict[str, Any] = None):
        super().__init__()
        extras = extras or {}
        assert "reward_spec" in extras, "prefix_math requires reward_spec"
        self.ground_truth = extras["reward_spec"]["ground_truth"]
        # the prefix travels with the row; without it we cannot score the full transcript
        self.prefix_text = extras.get("extra_info", {}).get("prefix_text", "")
        self.has_prefix = bool(self.prefix_text)

    def step(self, action: str) -> BaseTextEnvStepOutput:
        transcript = self.prefix_text + action
        reward = 1.0 if is_correct(transcript, self.ground_truth) else 0.0
        return BaseTextEnvStepOutput(
            observations=[],
            reward=reward,
            done=True,
            metadata={"has_prefix": self.has_prefix},
        )


# register in skyrl_gym/envs/__init__.py:
#   register(id="prefix_math",
#            entry_point="skyrl_gym.envs.prefix_math.env:PrefixMathEnv")
