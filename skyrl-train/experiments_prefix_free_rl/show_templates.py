"""
show_templates.py -- print the ACTUAL rendered prompts for every candidate model.

Do not take anyone's word (mine included) for what a chat template emits. Print it.
Templates differ across model families -- and even within Qwen (Qwen2.5's plain ChatML vs
Qwen3's think-wrapping hybrid template) -- and the differences are exactly where this project
breaks silently.

    python scripts/show_templates.py
"""
import sys, os
sys.path.append(os.path.dirname(__file__))
from transformers import AutoTokenizer
import common

Q = "Find the smallest n such that n! is divisible by 2^10."
PREFIX = "By Legendre's formula, the exponent of 2 in n! is"

CANDIDATES = [
    # PHASE A models -- both non-thinking, both verified to need NO custom chat_template
    # (Qwen2.5's stock template has no <think>/reasoning_content handling at all; see
    # common.py's _needs_qwen3_patch() SCOPE comment). Kept for reference below, commented
    # out: the earlier thinking-model phase's candidates -- do not re-add without re-verifying
    # qwen_prefix_continuation.jinja2 against them first (Qwen3-4B-Instruct-2507 and
    # Qwen3-4B-Thinking-2507 ship yet another, DIFFERENT stock template each).
    ("Qwen/Qwen2.5-1.5B-Instruct",               "POLICY   (non-thinking)"),
    ("Qwen/Qwen2.5-Math-7B-Instruct",            "prefix src (non-thinking)"),
    # ("deepseek-ai/DeepSeek-R1-Distill-Llama-8B", "POLICY   (thinking)"),
    # ("Qwen/Qwen3-4B",                            "prefix src (hybrid, thinking)"),
]

for name, role in CANDIDATES:
    print("\n" + "=" * 78)
    print(f"{name}\n{role}")
    print("=" * 78)
    try:
        tok = AutoTokenizer.from_pretrained(name)
    except Exception as e:
        print(f"  (skip: {e})")
        continue

    user = [{"role": "user", "content": Q}]

    std = tok.apply_chat_template(user, tokenize=False, add_generation_prompt=True)
    print("\n-- add_generation_prompt=True  (what a normal prompt looks like)")
    print("  " + repr(std))
    print(f"  ends with <think>? {'YES' if std.rstrip().endswith('<think>') or '<think>' in std[-20:] else 'no'}")

    # the continuation form -- only meaningful for the POLICY
    for think_open in ["<think>\n", ""]:
        try:
            cont = tok.apply_chat_template(
                user + [{"role": "assistant", "content": think_open}],
                tokenize=False, add_generation_prompt=False, continue_final_message=True)
            match = "IDENTICAL to std" if cont == std else "differs from std"
            print(f"\n-- continue_final_message, POLICY_THINK_OPEN={think_open!r}  -> {match}")
            print("  " + repr(cont))
        except Exception as e:
            print(f"\n-- continue_final_message, POLICY_THINK_OPEN={think_open!r} -> ERROR {e}")

    # what a PREFIXED prompt would look like
    try:
        pre = tok.apply_chat_template(
            user + [{"role": "assistant", "content": "<think>\n" + PREFIX}],
            tokenize=False, add_generation_prompt=False, continue_final_message=True)
        print("\n-- PREFIXED prompt (generation resumes at the end of this string)")
        print("  " + repr(pre))
        ok = pre.rstrip().endswith("in n! is")
        print(f"  ends mid-sentence, no turn terminator? {'YES' if ok else 'NO  <-- BROKEN'}")
        print(f"  number of <think> tags: {pre.count('<think>')}  (want exactly 1)")
    except Exception as e:
        print(f"  ERROR: {e}")

    # what common.py's actual pipeline produces for this model, AS the POLICY -- exercises
    # the same _needs_qwen3_patch()/qwen_prefix_continuation.jinja2 dispatch build_messages()
    # uses, so this stays honest if that dispatch logic ever changes.
    common.POLICY_MODEL = name
    try:
        no_pre = common.render_policy_prompt(tok, Q, None)
        pre = common.render_policy_prompt(tok, Q, PREFIX)
        # std used INSTRUCTION-free Q above; render_policy_prompt wraps Q in common.INSTRUCTION.
        # Recompute the correct baseline so this comparison isn't comparing different prompts.
        instr_std = tok.apply_chat_template(
            [{"role": "user", "content": common.INSTRUCTION.format(question=Q)}],
            tokenize=False, add_generation_prompt=True)
        print("\n-- common.render_policy_prompt() (what the pipeline ACTUALLY sends)")
        identical = no_pre == instr_std
        print(f"  no-prefix identical to std? {'YES' if identical else 'NO  <-- BROKEN'}")
        ends_ok = pre.rstrip().endswith("in n! is")
        # expected <think> count depends on POLICY_THINK_OPEN, not a hardcoded 1 -- see
        # common.assert_prefix_continuation()'s docstring for why (non-thinking models want 0)
        want_open = 1 if common.POLICY_THINK_OPEN.startswith("<think>") else 0
        tags_ok = pre.count("<think>") == want_open and pre.count("</think>") == 0
        print(f"  prefixed ends mid-sentence, {want_open} open <think>, zero </think>? "
              f"{'YES' if ends_ok and tags_ok else 'NO  <-- BROKEN'}")
        if not (identical and ends_ok and tags_ok):
            print(f"  no_pre={no_pre!r}\n  pre={pre!r}")
    except Exception as e:
        print(f"  ERROR: {e}")

print("""
================================================================================
WHAT TO LOOK FOR
================================================================================
For the POLICY model:
  - the continuation form with POLICY_THINK_OPEN must be IDENTICAL to the standard
    prompt. That identity is what lets us set one global chat_template_kwarg in SkyRL
    instead of patching framework code. If it fails, try POLICY_THINK_OPEN="".
  - the PREFIXED prompt must end mid-sentence with NO turn terminator, and contain
    exactly ONE <think> tag.

For the PREFIX SOURCE:
  - none of the above matters. It never takes a prefix -- stage 02 just samples it
    normally. What matters is whether its raw output HAS <think> tags, which decides
    `thinking=True/False` in extract_trace().
""")