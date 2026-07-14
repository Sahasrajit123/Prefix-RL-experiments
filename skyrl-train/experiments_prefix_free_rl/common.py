"""Shared constants + the prompt-construction logic. Everything else imports this."""
import os, re, json
from typing import List, Optional

# ---- models -----------------------------------------------------------------
# pi^0: the RL policy. Llama-3.1-8B backbone, long-CoT thinking model.
# (Paper uses Llama-3.1-8B-instruct distilled on OpenThoughtsV3; no public ckpt exists,
#  so we substitute an existing Llama-8B thinking distill. Swap here if you run the SFT.)
POLICY_MODEL = "deepseek-ai/DeepSeek-R1-Distill-Llama-8B"

# mu: the policy that generates D_off. Same-family (= POLICY_MODEL, self-improvement loop)
# or cross-family (paper Sec 5.1 shows Qwen3 prefixes work just as well on a Llama policy,
# and are far cheaper to obtain because the model is stronger).
OFFPOLICY_MODEL = "Qwen/Qwen3-4B"          # cross-family
# OFFPOLICY_MODEL = POLICY_MODEL           # same-family / self-improvement

DATA_ROOT = os.environ.get("PREFIXRL_DATA", os.path.expanduser("~/data/prefixrl"))

# ---- prefix band (paper: uniform random cut in [40%, 80%] of trace tokens) ---
PREFIX_FRAC_LO, PREFIX_FRAC_HI = 0.40, 0.80
N_PREFIXES_PER_PROBLEM = 3                  # -> 3:1 prefixed:no-prefix mixture

# MUST stay in sync with generator.max_input_length in configs/run_prefixrl.sh.
# If a prefix is left-truncated you destroy the strategy-revealing state that is the whole
# mechanism -- and you run an experiment guaranteed to show the method fails, for reasons
# that have nothing to do with the method. On 8xB200 (180GB/GPU) there is no excuse for it.
MAX_INPUT_LENGTH = 32768
RESERVE_TOKENS = 512                        # chat template + question + headroom


def assert_no_truncation(prefix_n_tokens):
    """Call before writing any parquet. Loud failure now beats a silent no-op later."""
    worst = max(prefix_n_tokens) if len(prefix_n_tokens) else 0
    assert worst + RESERVE_TOKENS < MAX_INPUT_LENGTH, (
        f"longest prefix is {worst} tokens; with {RESERVE_TOKENS} reserved that exceeds "
        f"max_input_length={MAX_INPUT_LENGTH}. Prefixes WILL be truncated and the method "
        f"becomes a no-op. Raise max_input_length (you have 180GB/GPU) -- do NOT shorten "
        f"the prefix band."
    )

INSTRUCTION = (
    "Solve the following problem. Reason step by step, and put your final answer "
    "within \\boxed{{}}.\n\n{question}"
)

# ---- THE CRITICAL BIT -------------------------------------------------------
# The prefix is a *partial assistant turn*, not a user message. We must produce a
# prompt that ends mid-CoT with NO closing turn token, so the model continues.
# HF's `continue_final_message=True` does exactly this: it renders the final
# assistant message without the end-of-turn marker.
#
# For DeepSeek-R1-Distill-*, apply_chat_template(add_generation_prompt=True) ends in
#     <|Assistant|><think>\n
# so we open <think> ourselves in the assistant content and let the template close nothing.

# ---- prompt construction ----------------------------------------------------
# TWO DIFFERENT RENDERINGS. Do not merge them.
#
#   render_policy_prompt   -- POLICY_MODEL only. Continuation form: the prompt ends mid-CoT
#                             so the model RESUMES from the prefix. Used by 01, 03, 04, SkyRL.
#   render_sampling_prompt -- OFFPOLICY_MODEL only. Plain generation. Used by 02.
#
# The off-policy model NEVER takes a prefix -- in stage 02 we just sample it normally to
# obtain a correct trace. It needs none of the continuation machinery, and forcing our
# DeepSeek-specific "<think>\n" into Qwen3's template would double its thinking tag.

# MODEL-SPECIFIC. DeepSeek-R1-Distill's template already emits <|Assistant|><think>\n for
# add_generation_prompt=True -- which is exactly why the empty-prefix continuation renders
# byte-identical to a standard prompt. A different policy model needs a different value here
# (possibly ""), and the identity MUST be re-verified. See assert_template_identity().
POLICY_THINK_OPEN = "<think>\n"

# ---- QWEN ---------------------------------------------------------------------
# Qwen3's stock chat template unconditionally wraps the LAST assistant message's content in
# its OWN '<think>\n...\n</think>\n\n' before appending our content -- even when we've already
# opened a think tag ourselves, and even under continue_final_message=True (which only trims
# the trailing end-of-turn marker; it doesn't touch this wrap). The result is TWO <think> tags:
# an empty CLOSED pair from the template, then our dangling open one after it -- generation
# resumes outside any reasoning block and the prefix does nothing.
#
# Fix: qwen_prefix_continuation.jinja2 is Qwen3's stock template with one change -- the
# assistant branch checks a `prefix_continuation` flag and, if set, emits content raw with no
# auto-wrap. See that file's docstring. Verified empirically (empty-prefix render byte-
# identical to standard add_generation_prompt=True; non-empty prefix renders with exactly one
# open, unclosed <think>).
#
# SCOPE: verified against Qwen/Qwen3-4B only (the current OFFPOLICY_MODEL / the Qwen checkpoint
# actually in play here). Other Qwen3 checkpoints ship different stock templates -- re-verify
# with show_templates.py / assert_template_identity() before pointing POLICY_MODEL at one.
QWEN_CHAT_TEMPLATE_PATH = os.path.join(os.path.dirname(__file__), "qwen_prefix_continuation.jinja2")


def _is_qwen(model_name: str) -> bool:
    return "qwen" in model_name.lower()


def _qwen_chat_template() -> str:
    with open(QWEN_CHAT_TEMPLATE_PATH) as f:
        return f.read()


def build_messages(question: str, prefix: Optional[str] = None):
    """
    For the POLICY. Every row ends with an assistant message; "no prefix" is the degenerate
    case of an EMPTY prefix -- the honest formulation, since PrefixRL's no-prefix row really
    IS a prefix of length zero.

    Why this shape: SkyRL applies chat-template kwargs GLOBALLY (one value for the whole
    dataset, per ppo_base_config.yaml). It cannot switch add_generation_prompt vs
    continue_final_message per row -- and continue_final_message=True on a row ending in a
    USER message would try to continue the USER's turn, silently producing garbage. Making
    every row end in an assistant turn means one global kwarg is correct for all rows and
    NO framework code needs patching.

    Qwen policies additionally get `prefix_continuation: True` on the assistant message --
    the flag qwen_prefix_continuation.jinja2 checks to skip its auto <think></think> wrap.
    DeepSeek's stock template needs no such flag (harmless no-op key for it), but DeepSeek
    ALSO auto-opens <think>\\n at add_generation_prompt=True while Qwen does not -- so unlike
    DeepSeek, Qwen must NOT get POLICY_THINK_OPEN prepended on the empty-prefix row, or the
    no-prefix training row would diverge from the standard eval prompt.
    """
    if _is_qwen(POLICY_MODEL):
        content = (POLICY_THINK_OPEN + prefix) if prefix else ""
        assistant_msg = {"role": "assistant", "content": content, "prefix_continuation": True}
    else:
        assistant_msg = {"role": "assistant", "content": POLICY_THINK_OPEN + (prefix or "")}
    return [
        {"role": "user", "content": INSTRUCTION.format(question=question)},
        assistant_msg,
    ]


def render_policy_prompt(tok, question: str, prefix: Optional[str] = None) -> str:
    """Continuation form. Uses the SAME kwargs SkyRL will use, so the offline scripts and the
    trainer see IDENTICAL prompts. If they diverged, the cliff experiment would be measuring a
    different prompt than the one you train on -- and the failure would look exactly like
    'the method doesn't work'.

    For Qwen, this ALSO must be the same chat_template SkyRL is configured with via
    `generator.chat_template.source=file` / `name_or_path=qwen_prefix_continuation.jinja2`
    (see configs/run_prefixrl.sh) -- passing build_messages()'s `prefix_continuation`-flagged
    messages through the STOCK Qwen template here would silently reintroduce the double-<think>
    bug in the offline scripts even though training was patched, or vice versa."""
    kwargs = {"chat_template": _qwen_chat_template()} if _is_qwen(POLICY_MODEL) else {}
    return tok.apply_chat_template(
        build_messages(question, prefix),
        tokenize=False,
        add_generation_prompt=False,
        continue_final_message=True,
        **kwargs,
    )


def render_sampling_prompt(tok, question: str) -> str:
    """Plain generation, for the OFF-POLICY model in stage 02. No prefix, no continuation.
    Let that model's own template do whatever it does with thinking tags."""
    return tok.apply_chat_template(
        [{"role": "user", "content": INSTRUCTION.format(question=question)}],
        tokenize=False,
        add_generation_prompt=True,
    )


def assert_template_identity(tok):
    """
    THE PRECONDITION for the no-patch approach. Must hold for POLICY_MODEL.

    If the empty-prefix continuation does NOT render identically to a standard
    add_generation_prompt prompt, then your no-prefix TRAINING rows differ from the prompts
    used at EVAL, and every number you produce is subtly wrong.

    Goes through render_policy_prompt (the SAME function build_messages/04_build_dataset.py
    use) rather than reimplementing the render inline, so this actually exercises the Qwen
    custom-template branch too. Verified true for DeepSeek-R1-Distill-Llama-8B and for
    Qwen3-4B (via qwen_prefix_continuation.jinja2). NOT guaranteed for any other model --
    re-run this if you swap POLICY_MODEL.
    """
    q_text = "What is 2+2?"
    std = tok.apply_chat_template(
        [{"role": "user", "content": INSTRUCTION.format(question=q_text)}],
        tokenize=False, add_generation_prompt=True)
    ours = render_policy_prompt(tok, q_text, prefix=None)
    if std != ours:
        raise AssertionError(
            "Empty-prefix continuation != standard prompt for this policy model.\n"
            f"  standard: {std!r}\n  ours:     {ours!r}\n"
            "Adjust POLICY_THINK_OPEN (try '') until they match, add a _is_qwen()-style "
            "branch with a custom chat_template for this model family, or fall back to "
            "patching SkyRL's tokenization instead of using chat_template_kwargs."
        )
    return True


# ---- THE REWARD FUNCTION ----------------------------------------------------
# There is NO reward model. This is RLVR: rule-based verifiable reward.
# Binary, deterministic, no learned component, no preference data, nothing to train.
#
# Symbolic equivalence is NOT optional. On OMNI-MATH, \frac{1}{2} == 0.5 == \dfrac12
# == \tfrac{1}{2}, and a string matcher calls three of those wrong. Those false negatives
# poison the pipeline in TWO places:
#   (1) rejection sampling -- you discard correct traces, shrinking D_off
#   (2) RL -- you zero out genuinely-correct rollouts, corrupting the advantages
# Neither shows up as an error. Both just make the method look like it doesn't work.
from math_verify import parse, verify   # uv pip install math-verify


def is_correct(transcript: str, ground_truth: str) -> bool:
    """
    `transcript` MUST be prefix + completion, never the completion alone.

    With 40-80% cuts the \\boxed{} is nearly always in the completion -- but when a cut
    lands late in a trace where the model already committed to an answer, scoring the
    completion alone silently returns 0. Do not "simplify" this.
    """
    if not transcript or not ground_truth:
        return False
    try:
        gold = parse(str(ground_truth))
        pred = parse(transcript)          # math_verify finds the last \boxed{} itself
        if not gold or not pred:
            return False
        return bool(verify(gold, pred))
    except Exception:
        return False                      # timeouts / unparseable sympy -> not correct


def jdump(objs, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        for o in objs: f.write(json.dumps(o) + "\n")

def jload(path):
    with open(path) as f: return [json.loads(l) for l in f]


# ---- verifier self-test -----------------------------------------------------
# Run: python scripts/common.py
# A broken verifier is invisible in every training curve you will look at. Test it.
if __name__ == "__main__":
    CASES = [
        # (transcript, gold, expected)
        (r"so the answer is \boxed{\frac{1}{2}}",      "0.5",            True),
        (r"\boxed{\dfrac{1}{2}}",                       r"\frac{1}{2}",   True),
        (r"\boxed{2\sqrt{3}}",                          r"2\sqrt3",       True),
        (r"\boxed{90^\circ}",                           "90",             True),
        (r"first \boxed{7}, on reflection \boxed{42}",  "42",             True),   # last box wins
        (r"\boxed{41}",                                 "42",             False),
        (r"no box here at all",                         "42",             False),
        (r"\boxed{x+1}",                                "1+x",            True),
    ]
    bad = 0
    for t, g, exp in CASES:
        got = is_correct(t, g)
        ok = got == exp
        bad += not ok
        print(f"  [{'ok  ' if ok else 'FAIL'}] gold={g!r:20s} -> {got}  (want {exp})")
    print("\nverifier OK" if not bad else f"\n{bad} FAILURES -- fix before generating D_off")