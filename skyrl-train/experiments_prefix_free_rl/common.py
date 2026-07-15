"""Shared constants + the prompt-construction logic. Everything else imports this."""
import os, json
from typing import Optional

# ---- models -----------------------------------------------------------------
# PHASE A: pi^0 is a SMALL, NON-THINKING policy -- Qwen2.5-1.5B-Instruct. On MATH level 5 it
# sits in the pass@k~=0 regime PrefixRL targets, while staying on-distribution for a PRM
# (needed in later phases). It has no <think> block at all; see POLICY_THINK_OPEN below.
#
# Earlier phase used a long-CoT THINKING policy instead (DeepSeek-R1-Distill-Llama-8B, or
# Qwen3-4B) -- kept here only as a comment because the thinking-vs-non-thinking distinction
# changes POLICY_THINK_OPEN and the Qwen-template dispatch (_needs_qwen3_patch()) below. Do
# not resurrect either without re-running assert_template_identity/assert_prefix_continuation.
#   POLICY_MODEL = "deepseek-ai/DeepSeek-R1-Distill-Llama-8B"   # thinking, Llama backbone
#   POLICY_MODEL = "Qwen/Qwen3-4B"                                # thinking, Qwen3 hybrid
POLICY_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"

# mu: the policy that generates D_off. PHASE A uses Qwen2.5-Math-7B-Instruct -- strong
# in-family (Qwen2.5) math model, ALSO non-thinking, producing clean plain-prose MATH
# solutions. Cross-family relative to POLICY_MODEL's own weight class, but same tokenizer
# family/template, which simplifies the answer-leak guard (see leaks_answer()).
OFFPOLICY_MODEL = "Qwen/Qwen2.5-Math-7B-Instruct"
##OFFPOLICY_MODEL = POLICY_MODEL           # same-family / self-improvement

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
# prompt that ends mid-solution with NO closing turn token, so the model continues.
# HF's `continue_final_message=True` does exactly this: it renders the final
# assistant message without the end-of-turn marker.
#
# THINKING vs NON-THINKING policies need different content in that assistant message:
#
#   Thinking (e.g. DeepSeek-R1-Distill, Qwen3-4B hybrid): reasoning lives inside an explicit
#   <think>...</think> block. To continue mid-reasoning you must open that block yourself --
#   content = "<think>\n" + prefix -- and the prompt must end with no </think> and no
#   end-of-turn token, so generation resumes INSIDE the reasoning. Some templates (DeepSeek)
#   already auto-open <think>\n at add_generation_prompt=True; others (Qwen3) force-wrap the
#   last assistant message's content in a fresh, CLOSED <think></think> regardless of what you
#   put there, which silently defeats the continuation -- see _needs_qwen3_patch() below.
#
#   Non-thinking (PHASE A: Qwen2.5-1.5B-Instruct): there is no <think> block at all. Reasoning
#   is plain prose in the response body, so there is nothing to open -- content = prefix,
#   verbatim. Do NOT add a <think> tag for a non-thinking model: there's no matching close, the
#   model was never trained to reason inside one, and you'd be feeding it out-of-distribution
#   formatting.
#
# Both cases are unified by ONE constant, POLICY_THINK_OPEN, prepended to the prefix in
# build_messages() -- "<think>\n" for a thinking policy, "" for a non-thinking one. It MUST be
# re-verified (assert_template_identity + assert_prefix_continuation) whenever POLICY_MODEL
# changes; a wrong value fails silently, not loudly.

# ---- prompt construction ----------------------------------------------------
# TWO DIFFERENT RENDERINGS. Do not merge them.
#
#   render_policy_prompt   -- POLICY_MODEL only. Continuation form: the prompt ends mid-solution
#                             so the model RESUMES from the prefix. Used by 01, 03, 04, SkyRL.
#   render_sampling_prompt -- OFFPOLICY_MODEL only. Plain generation. Used by 02.
#
# The off-policy model NEVER takes a prefix -- in stage 02 we just sample it normally to
# obtain a correct trace. It needs none of the continuation machinery, so render_sampling_prompt
# never touches POLICY_THINK_OPEN or the Qwen3 template patch below.

# PHASE A value: Qwen2.5-1.5B-Instruct is non-thinking -- no <think> block exists, so there is
# nothing to open. See "THE CRITICAL BIT" above. If you swap POLICY_MODEL back to a thinking
# model, this needs to become "<think>\n" again (verified true for DeepSeek-R1-Distill, whose
# template auto-opens <think>\n at add_generation_prompt=True -- exactly why ITS empty-prefix
# continuation rendered byte-identical to a standard prompt). ALWAYS re-verify with
# assert_template_identity() after changing this -- a wrong value fails silently.
POLICY_THINK_OPEN = ""

# ---- QWEN3 (thinking-hybrid template only -- NOT Qwen2.5) --------------------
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
# SCOPE: verified against Qwen/Qwen3-4B only, and it is QWEN3-SPECIFIC -- Qwen2.5's chat
# template (checked directly: plain ChatML, no <think>/reasoning_content handling of any kind,
# content emitted raw) does NOT have the double-wrap bug and does NOT need this patch. Do not
# widen the match below to "any model with 'qwen' in the name" again -- that already broke once
# (routed Qwen2.5-Instruct through the Qwen3 template, which would have silently dropped
# Qwen2.5's default system prompt). Match on the specific verified checkpoint family instead.
QWEN_CHAT_TEMPLATE_PATH = os.path.join(os.path.dirname(__file__), "qwen_prefix_continuation.jinja2")


def _needs_qwen3_patch(model_name: str) -> bool:
    """True only for the Qwen3 hybrid-thinking template family this patch was verified
    against (see SCOPE comment above) -- NOT for Qwen2.5 or any other 'qwen'-named model."""
    return "qwen3" in model_name.lower()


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

    Qwen3-hybrid policies additionally get `prefix_continuation: True` on the assistant
    message -- the flag qwen_prefix_continuation.jinja2 checks to skip its auto <think></think>
    wrap (see _needs_qwen3_patch()). Everything else (DeepSeek, Qwen2.5, any other non-Qwen3
    template) needs no such flag (harmless no-op key if present) -- POLICY_THINK_OPEN alone
    handles the difference: "<think>\\n" for a thinking model whose template auto-opens
    <think> at add_generation_prompt=True (DeepSeek), "" for a non-thinking model with no
    <think> concept at all (Qwen2.5). Get this wrong and the no-prefix training row silently
    diverges from the standard eval prompt -- see assert_template_identity().
    """
    if _needs_qwen3_patch(POLICY_MODEL):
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

    For a Qwen3-hybrid policy, this ALSO must be the same chat_template SkyRL is configured
    with via `generator.chat_template.source=file` / `name_or_path=qwen_prefix_continuation.jinja2`
    (see configs/run_prefixrl.sh) -- passing build_messages()'s `prefix_continuation`-flagged
    messages through the STOCK Qwen3 template here would silently reintroduce the double-<think>
    bug in the offline scripts even though training was patched, or vice versa. Not relevant for
    Qwen2.5 or any other non-Qwen3 model -- see _needs_qwen3_patch()."""
    kwargs = {"chat_template": _qwen_chat_template()} if _needs_qwen3_patch(POLICY_MODEL) else {}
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
            "Adjust POLICY_THINK_OPEN (try '') until they match, add a _needs_qwen3_patch()-"
            "style branch with a custom chat_template for this model family, or fall back to "
            "patching SkyRL's tokenization instead of using chat_template_kwargs."
        )
    return True


def assert_prefix_continuation(tok, question: str = "Find the smallest n such that n! is divisible by 2^10.",
                                prefix: str = "By Legendre's formula, the exponent of 2 in n! is"):
    """
    THE OTHER PRECONDITION, sibling to assert_template_identity(). That one checks the
    EMPTY-prefix degenerate case; this one checks an ACTUAL non-empty prefix renders so the
    model can continue reasoning inside it (thinking models), or continues the plain-prose
    response body (non-thinking models), rather than resuming after a closed </think> (Qwen3's
    stock-template bug -- see qwen_prefix_continuation.jinja2) or after a duplicate <think> tag.

    The expected '<think>' count depends on POLICY_THINK_OPEN, not a hardcoded 1: a thinking
    policy (POLICY_THINK_OPEN="<think>\\n") must produce exactly one open tag; a non-thinking
    policy (POLICY_THINK_OPEN="") must produce ZERO -- there's no think block to have opened,
    and a stray one would mean something injected out-of-distribution formatting.

    A prefixed row (via render_policy_prompt) must:
      1. End mid-sentence, with no turn-terminator token appended after the prefix text.
      2. Contain the model-appropriate number of '<think>' tags, and ZERO '</think>' tags
         (a closed think tag always means the prefix got auto-closed and generation would
         resume outside the reasoning block, for either model type).
    """
    rendered = render_policy_prompt(tok, question, prefix)
    problems = []
    if not rendered.rstrip().endswith(prefix.rstrip()):
        problems.append("does not end mid-sentence at the prefix -- a turn terminator or "
                         "extra content got appended after it")
    want_open = 1 if POLICY_THINK_OPEN.startswith("<think>") else 0
    n_open, n_close = rendered.count("<think>"), rendered.count("</think>")
    if n_open != want_open:
        problems.append(f"found {n_open} '<think>' tags, want exactly {want_open} "
                         f"(POLICY_THINK_OPEN={POLICY_THINK_OPEN!r})")
    if n_close != 0:
        problems.append(f"found {n_close} '</think>' tags, want 0 -- the prefix got "
                         "auto-closed, so generation would resume OUTSIDE the reasoning block")
    if problems:
        raise AssertionError(
            "Prefixed continuation is broken for this policy model:\n  - "
            + "\n  - ".join(problems)
            + f"\n  rendered: {rendered!r}"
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


def _last_boxed(text: str) -> Optional[str]:
    """Return '\\boxed{...}' for the LAST \\boxed{} occurrence in `text` (balanced-brace
    aware, so \\boxed{\\frac{1}{2}} isn't truncated at the inner '}'), or None if there is no
    boxed expression at all.

    Why this exists: math_verify's own boxed-matching regex is DESIGNED to combine multiple
    \\boxed{} occurrences into a SET when they're joined by a comma/and/or -- for genuinely
    multi-valued answers like "x=1 or x=2". But a reasoning transcript that second-guesses an
    early scratch answer ("...\\boxed{7}, on reflection ... \\boxed{42}") also has a comma
    between boxes, so math_verify parses it as the SET {7, 42} instead of picking 42. That's
    not a bug in math_verify -- boxed='last'/'all'/'none' in NormalizationConfig doesn't
    affect it either, since the combining happens at the regex-extraction stage, before
    normalization. Isolating the last \\boxed{} ourselves before calling parse() sidesteps it.
    """
    marker = "\\boxed{"
    idx = text.rfind(marker)
    if idx == -1:
        return None
    i = idx + len(marker)
    depth = 1
    start = i
    while i < len(text) and depth:
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
        i += 1
    if depth:
        return None   # unbalanced -- bail out, let the caller fall back to the raw text
    return "\\boxed{" + text[start:i - 1] + "}"


def is_correct(transcript: str, ground_truth: str) -> bool:
    """
    `transcript` MUST be prefix + completion, never the completion alone.

    With 40-80% cuts the \\boxed{} is nearly always in the completion -- but when a cut
    lands late in a trace where the model already committed to an answer, scoring the
    completion alone silently returns 0. Do not "simplify" this.

    `ground_truth` gets wrapped in '$...$' before parsing. Without LaTeX delimiters,
    math_verify's parse() falls back to a naive expression extractor that truncates bare
    LaTeX at the first token -- e.g. parse('2\\sqrt3') silently returns just `2`, and
    parse('1+x') returns just `1`. Wrapped in '$...$' it goes through the real LaTeX parser
    and extracts the whole expression. See the module self-test below (`python common.py`)
    for the cases this fixes.

    parsing_timeout=None / timeout_seconds=None: THE PRODUCTION-CRITICAL BIT. math_verify's
    default timeout mechanism uses signal.alarm(), which Python only permits in the main
    thread -- confirmed via math_verify's own source (parser.py/grader.py ship the exact
    error message: "doesn't support threaded environment due to usage of signal.alarm()").
    PrefixMathEnv.step() (which calls this function) runs inside SkyRLGymGenerator's
    ThreadPoolExecutor (`max_env_workers`, skyrl_gym_generator.py's
    _run_in_executor_if_available) -- NOT the main thread. With the default timeout, every
    single call raised inside that worker thread, and the `except Exception: return False`
    below silently swallowed it -- so EVERY reward during real training was False regardless
    of correctness, even though this function tests correct in a plain (main-thread) script.
    Confirmed directly: a real training rollout that generated the exact right boxed answer
    (matching ground truth) still scored 0 reward, while calling is_correct() on that identical
    transcript from a plain script returned True. Disabling the timeout is math_verify's own
    documented fix for threaded use ("set parsing_timeout=None... you need to handle the
    timeouting yourself") -- we accept unbounded parse time rather than reintroducing signals.
    """
    if not transcript or not ground_truth:
        return False
    try:
        gold = parse(f"${ground_truth}$", parsing_timeout=None)
        pred_text = _last_boxed(transcript) or transcript
        pred = parse(pred_text, parsing_timeout=None)
        if not gold or not pred:
            return False
        return bool(verify(gold, pred, timeout_seconds=None))
    except Exception:
        return False                      # unparseable sympy -> not correct (no more timeouts)


def leaks_answer(prefix_text: str) -> bool:
    """
    THE ANSWER-LEAK GUARD. True if a CUT, mid-solution `prefix_text` already contains a
    \\boxed{} -- i.e. the truncated trace has already revealed the final answer.

    Why this matters specifically for a NON-THINKING prefix source (PHASE A: Qwen2.5-Math-7B-
    Instruct): its reasoning and its \\boxed{} answer live in the same plain-prose region with
    nothing separating them -- no </think> boundary to cut before. A thinking source at least
    keeps the boxed answer OUTSIDE the </think> block, so a cut inside the reasoning is safe by
    construction; a non-thinking source has no such safety margin. An aggressive cut (up to the
    80% end of the PREFIX_FRAC band) can therefore land AFTER the source model already wrote
    "\\boxed{answer}", handing the policy the answer for free: the env scores
    prefix_text + completion, and with the answer already boxed in the prompt, any completion
    (including a bad or empty one) tends to score reward=1 -- free reward, teaches nothing, and
    makes the cliff plot look fantastic for the wrong reason.

    Deliberately does NOT take a ground_truth argument (see the sanity-check snippet in
    TASK.md, which calls this as `leaks_answer(p)` on prefix text alone, without needing to
    know which problem `p` came from) -- ANY \\boxed{} in a prefix is already a leak, correct
    or not, because it signals the cut landed past where the source committed to an answer.
    """
    return _last_boxed(prefix_text) is not None


def extract_boxed_answer(text: str) -> Optional[str]:
    """Like _last_boxed() but returns just the INNER content, not the '\\boxed{...}' wrapper.

    For datasets with no separate `answer` field -- e.g. lighteval/MATH-Hard's `solution`
    column is a full worked solution ending in \\boxed{...}, with the ground truth living
    only inside that box. Returns None if there's no boxed expression to extract."""
    wrapped = _last_boxed(text)
    return wrapped[len("\\boxed{"):-1] if wrapped is not None else None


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

    # ---- prompt-continuation self-test ---------------------------------------
    # assert_template_identity/assert_prefix_continuation are only meaningful for whatever
    # model build_messages()/render_policy_prompt() will actually be asked to render for --
    # i.e. POLICY_MODEL. OFFPOLICY_MODEL never goes through render_policy_prompt in the real
    # pipeline (stage 02 samples it plainly, see render_sampling_prompt), but we check it here
    # too, AS IF it were the policy: it's one line-of-code swap away (see the commented-out
    # OFFPOLICY_MODEL = POLICY_MODEL alternative above) from actually being used that way, and
    # it's cheap regression coverage for whatever model happens to be plugged in there.
    from transformers import AutoTokenizer
    print("\n" + "=" * 70)
    print("prompt-continuation self-test (identity + prefix continuation)")
    print("=" * 70)
    prompt_bad = 0
    for label, model_name in [("POLICY_MODEL", POLICY_MODEL), ("OFFPOLICY_MODEL", OFFPOLICY_MODEL)]:
        print(f"\n-- {label} = {model_name!r} (checked as-if it were POLICY_MODEL)")
        POLICY_MODEL = model_name   # both assert_* fns dispatch on this module-level constant
        tok = AutoTokenizer.from_pretrained(model_name)
        try:
            assert_template_identity(tok)
            print("  [ok  ] identity: no-prefix row == standard eval prompt")
        except AssertionError as e:
            print(f"  [FAIL] identity: {e}")
            prompt_bad += 1
        try:
            assert_prefix_continuation(tok)
            want_open = 1 if POLICY_THINK_OPEN.startswith("<think>") else 0
            print(f"  [ok  ] continuation: prefixed row ends mid-sentence, "
                  f"{want_open} open <think>, zero </think>")
        except AssertionError as e:
            print(f"  [FAIL] continuation: {e}")
            prompt_bad += 1
    print("\nprompt-continuation OK" if not prompt_bad
          else f"\n{prompt_bad} FAILURES -- fix before generating D_off / training")