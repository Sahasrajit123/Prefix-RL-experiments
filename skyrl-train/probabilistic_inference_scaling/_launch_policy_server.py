"""Launches skyrl_train's vLLM server with a workaround for a transformers 4.57.3 bug.

transformers' `_patch_mistral_regex()` calls `huggingface_hub.model_info()`
unconditionally for any `from_pretrained("Qwen/...")` call by repo id, ignoring
HF_HUB_OFFLINE/TRANSFORMERS_OFFLINE. That means loading a Qwen model by repo id
still hits the network even with a complete local cache and offline env vars set.
Stubbing out `model_info()` here (rather than editing skyrl_train's shared
vllm_server.py or the POLICY_MODEL constant in experiments_prefix_free_rl/common.py,
which is also used for chat-template family detection) sidesteps the bug without
touching code used elsewhere.

The stub must return an object with a `.tags` attribute, not None:
`_patch_mistral_regex`'s `is_base_mistral()` helper does `model.tags is not None`
straight after calling `model_info()`, so returning None crashes with
`AttributeError: 'NoneType' object has no attribute 'tags'` instead of skipping the
network call cleanly. An empty tags list also gives the correct answer (Qwen isn't a
mistral model, so the regex patch shouldn't apply).
"""

import runpy
from types import SimpleNamespace

import huggingface_hub

huggingface_hub.model_info = lambda *args, **kwargs: SimpleNamespace(tags=[])

runpy.run_module("skyrl_train.inference_engines.vllm.vllm_server", run_name="__main__")
