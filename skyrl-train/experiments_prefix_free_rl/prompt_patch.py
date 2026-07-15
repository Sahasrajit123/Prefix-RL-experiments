"""
THE ONE PATCH. Read this before you run anything.

SkyRL's default prompt dataset does roughly:

    tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=...)

If you hand it our prefixed rows -- which end with an *assistant* message -- that call
appends a closing end-of-turn token and then opens a NEW assistant turn. The model would
see the prefix as a completed answer and start over. Everything would still "run". Rewards
would just be quietly terrible and you'd spend a week blaming the advantage estimator.

We need continuation semantics: render the final assistant message WITHOUT its terminator
so generation resumes mid-CoT. HF supports this natively via `continue_final_message=True`.

WHERE THE SEAM ACTUALLY IS (this checkout, grepped -- do not trust the version-agnostic
advice below without re-grepping on a different tag):

  `PromptDataset._read_files_and_tokenize` (skyrl_train/dataset/dataset.py) calls
  apply_chat_template(doc[prompt_key], add_generation_prompt=True) -- but ONLY to measure
  length for filtering overlong rows. It hard-codes add_generation_prompt=True and is NOT
  what tokenizes the prompt actually handed to generation. Patching it (the sketch an
  earlier version of this file suggested -- subclassing PromptDataset) does NOT fix
  continuation; it only fixes the filter's length estimate.

  The real seam is `SkyRLGymGenerator` (skyrl_train/generators/skyrl_gym_generator.py),
  which calls `self.tokenizer.apply_chat_template(messages, **self.generator_cfg.chat_template_kwargs,
  chat_template=self.custom_chat_template)` at each of its templating call sites (initial
  prompt, per-turn retokenization, obs-ids). Both knobs are already first-class config, no
  code patch needed:
    - `generator.chat_template_kwargs.continue_final_message=true`  -- the HF kwarg itself.
    - `generator.chat_template.source=file` / `generator.chat_template.name_or_path=<path>`
      -- an optional CUSTOM chat_template, resolved by get_custom_chat_template() in
      skyrl_train/generators/utils.py, that overrides the tokenizer's built-in template on
      every apply_chat_template call SkyRLGymGenerator makes. This is what Qwen needs (see
      qwen_prefix_continuation.jinja2) -- DeepSeek doesn't need it and should leave
      `generator.chat_template` unset so it falls back to the tokenizer's own template.
  See configs/run_prefixrl.sh for how these get set on the launch command.

Run `python prompt_patch.py --selftest` FIRST. It prints the rendered prompt. Read it with
your own eyes. This is the single highest-value 30 seconds in the whole project.
"""
from transformers import AutoTokenizer


def render(tok, messages, chat_template=None):
    """Mirrors what SkyRLGymGenerator does per-call: apply_chat_template with
    continue_final_message=True whenever the row ends in an assistant turn (our prefix rows
    always do -- see build_messages), optionally overridden with a custom chat_template
    (Qwen only; see common.render_policy_prompt)."""
    kwargs = {"chat_template": chat_template} if chat_template else {}
    if messages and messages[-1]["role"] == "assistant":
        return tok.apply_chat_template(
            messages, tokenize=False,
            add_generation_prompt=False,
            continue_final_message=True,
            **kwargs,
        )
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **kwargs)


if __name__ == "__main__":
    import argparse, sys, os
    sys.path.append(os.path.join(os.path.dirname(__file__), "..", "scripts"))
    import common
    from common import POLICY_MODEL, build_messages, _needs_qwen3_patch, _qwen_chat_template

    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--model", default=POLICY_MODEL)
    a = ap.parse_args()

    # build_messages() branches on common.POLICY_MODEL, not a local variable -- keep them
    # in sync so --model actually changes which template/flag path gets exercised.
    common.POLICY_MODEL = a.model

    tok = AutoTokenizer.from_pretrained(a.model)
    Q = "Find the smallest positive integer n such that n! is divisible by 2^10."
    P = "Let me think about this. By Legendre's formula, the exponent of 2 in n! is"
    custom_template = _qwen_chat_template() if _needs_qwen3_patch(a.model) else None

    print("=" * 70, "\nNO-PREFIX PROMPT:\n" + "=" * 70)
    print(repr(render(tok, build_messages(Q), chat_template=custom_template)))

    print("\n" + "=" * 70, "\nPREFIXED PROMPT:\n" + "=" * 70)
    out = render(tok, build_messages(Q, P), chat_template=custom_template)
    print(repr(out))

    print("\n" + "=" * 70, "\nCHECKS\n" + "=" * 70)
    ok = True
    if not out.rstrip().endswith("in n! is"):
        print("FAIL: prompt does not end mid-sentence at the prefix. "
              "A turn terminator got appended -- continuation is broken."); ok = False
    if out.count("<think>") > 1:
        print("FAIL: duplicate <think> tag (template opens one AND we opened one). "
              "If this is a Qwen3-hybrid policy, qwen_prefix_continuation.jinja2 isn't being "
              "used -- check _needs_qwen3_patch(common.POLICY_MODEL) and chat_template wiring. "
              "Otherwise drop the manual '<think>\\n' in common.build_messages."); ok = False
    if out.count("</think>") > 0:
        print("FAIL: prefix got auto-closed with </think> -- generation would resume OUTSIDE "
              "the reasoning block, making the prefix decorative. Check for a template that "
              "force-wraps the last assistant message (this is exactly the Qwen3 stock-"
              "template bug qwen_prefix_continuation.jinja2 exists to avoid)."); ok = False
    print("PASS -- prompt continues mid-CoT with no closing turn token." if ok
          else "^^^ fix before running anything else.")
