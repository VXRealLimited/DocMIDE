"""Reward functions for GRPO training.

Implements four-component reward:
Format Coherence, Grounding Quality, Stepwise Reasoning, and
Answer Accuracy. Each function scores a batch of completions against
the reference fields carried through by data_prep.py's GRPO rows (solution,
reference_raw_data) and returns one float per completion, per the TRL
RewardFunc contract.
"""

import re
from collections import Counter

from common.text_extract import completion_text, extract_answer, extract_thinking

_RAW_TAG_RE = re.compile(r"<raw>(.*?)</raw>", re.DOTALL)
_NUMBER_RE = re.compile(r"\d{2,}")
_QUOTE_RE = re.compile(r'["\']([^"\']{2,40})["\']')
_NUM = r'-?\d[\d,]*\.?\d*'
_OP = r'[+\-*/×÷]'
_HS = r'[^\S\n]*'
_EQUATION_RE = re.compile(
    r'(%s(?:%s%s%s%s)+)%s=%s(%s)' % (_NUM, _HS, _OP, _HS, _NUM, _HS, _HS, _NUM)
)
_TERM_RE = re.compile(r'(%s)?%s(%s)' % (_OP, _HS, _NUM))
_MONEY_RE = re.compile(r'-?\d[\d,]*\.\d+')

# Multiplication and division may be written with ASCII or typographic symbols,
# so both spellings map to the same evaluator. Division by zero yields None,
# which _equation_holds() treats as a step that does not hold.
_OPS = {
    "+": lambda a, b: a + b,
    "-": lambda a, b: a - b,
    "*": lambda a, b: a * b,
    "×": lambda a, b: a * b,
    "/": lambda a, b: a / b if b != 0 else None,
    "÷": lambda a, b: a / b if b != 0 else None,
}


def _extract_facts(text: str) -> Counter:
    """Multiset F(x) of concrete, checkable facts: multi-digit numbers (dates,
    amounts, codes) and quoted field values/names. Kept as a multiset (not a
    set) per the paper's grounding-quality definition, which counts repeated
    occurrences."""
    facts = Counter(_NUMBER_RE.findall(text))
    facts.update(m.strip() for m in _QUOTE_RE.findall(text))
    return facts


def _to_float(token: str) -> float:
    return float(token.replace(",", ""))


def _extract_equations(text: str) -> list[tuple[str, float]]:
    """All arithmetic lines "A op B (op C ...) = R" shown in the text, returned as
    (expression, stated_result) pairs. Operators are + - * / (typographic x and
    division-sign spellings included). Whole expressions are captured, so a correct
    multi-term line like "12 + 12 + 13 = 37" is evaluated as written rather than
    being mistaken for the trailing pair "12 + 13 = 37"."""
    equations = []
    for expr, rhs in _EQUATION_RE.findall(text):
        try:
            equations.append((expr, _to_float(rhs)))
        except ValueError:
            continue
    return equations


def _operands(expr: str) -> list[float]:
    """The numeric operands of an equation's left-hand side, in order."""
    values = []
    for _, num in _TERM_RE.findall(expr):
        try:
            values.append(_to_float(num))
        except ValueError:
            return []
    return values


def _eval_expression(expr: str):
    """Left-to-right value of an additive/multiplicative chain, or None if it cannot
    be evaluated (e.g. a division by zero)."""
    total = None
    for op, num in _TERM_RE.findall(expr):
        try:
            value = _to_float(num)
        except ValueError:
            return None
        if total is None:
            total = value
            continue
        fn = _OPS.get(op or "+")
        if fn is None:
            return None
        total = fn(total, value)
        if total is None:
            return None
    return total


def _equation_holds(expr: str, stated: float, tol: float = 0.01) -> bool:
    actual = _eval_expression(expr)
    if actual is None:
        return False
    return abs(actual - stated) <= tol


def _try_consume(pool: list[float], values: list[float], tol: float = 0.01) -> bool:
    """Attempts to remove one occurrence of each of `values` from `pool` (matching
    within tolerance). All-or-nothing: if any value can't be found, `pool` is left
    untouched and False is returned."""
    remaining = list(pool)
    for value in values:
        idx = next((i for i, p in enumerate(remaining) if abs(p - value) <= tol), None)
        if idx is None:
            return False
        remaining.pop(idx)
    pool[:] = remaining
    return True


def answer_accuracy(prompts, completions, solution, **kwargs) -> list[float]:
    """Strict binary outcome -- 1.0 if the extracted final value exactly
    matches (or contains) the reference solution, 0.0 otherwise. No partial
    credit for near misses, per the paper's Answer Accuracy definition."""
    rewards = []
    for completion, sol in zip(completions, solution):
        pred = extract_answer(completion_text(completion)).strip().lower()
        exp = str(sol).strip().lower()
        rewards.append(1.0 if (exp == pred or exp in pred) else 0.0)
    return rewards


def grounding_quality(prompts, completions, reference_raw_data, **kwargs) -> list[float]:
    """Average of recall, precision, and usage, computed over multisets of
    primitive tokens F(.):

        recall    = |F(ref) ∩ F(raw)|   / |F(ref)|
        precision = |F(ref) ∩ F(raw)|   / |F(raw)|
        usage     = |F(exec) ∩ F(raw)|  / |F(ref)|

    where `raw` is the candidate's <raw> evidence block and `exec` is its
    post-<raw> derivation text. A missing or empty evidence block scores 0.0."""
    rewards = []
    for completion, ref_raw in zip(completions, reference_raw_data):
        thinking = extract_thinking(completion_text(completion))
        match = _RAW_TAG_RE.search(thinking)
        if not match:
            rewards.append(0.0)
            continue

        raw_facts = _extract_facts(match.group(1))
        if not sum(raw_facts.values()):
            rewards.append(0.0)
            continue

        ref_facts = _extract_facts(ref_raw or "")
        overlap = sum((ref_facts & raw_facts).values())
        recall = (overlap / sum(ref_facts.values())) if ref_facts else 0.5
        precision = overlap / sum(raw_facts.values())

        exec_facts = _extract_facts(thinking[match.end():])
        usage_overlap = sum((exec_facts & raw_facts).values())
        usage = (usage_overlap / sum(ref_facts.values())) if ref_facts else 0.5

        rewards.append((recall + precision + usage) / 3)
    return rewards


def format_coherence(prompts, completions, **kwargs) -> list[float]:
    """Fraction of the four required structural components present and
    parseable in the completion -- planning trace, raw evidence block,
    stepwise execution trace, final answer."""
    rewards = []
    for completion in completions:
        text = completion_text(completion)
        thinking = extract_thinking(text)
        match = _RAW_TAG_RE.search(thinking)

        has_plan = bool(match) and bool(thinking[: match.start()].strip())
        has_evidence = bool(match) and len(match.group(1).strip()) >= 3
        has_exec = bool(match) and bool(_extract_equations(thinking[match.end():]))
        has_answer = bool(extract_answer(text).strip())

        components = (has_plan, has_evidence, has_exec, has_answer)
        rewards.append(sum(components) / len(components))
    return rewards


def stepwise_reasoning(prompts, completions, reference_raw_data, **kwargs) -> list[float]:
    """ℓ_seq / k, using dynamic
    accumulator-pattern relaxation for associative arithmetic chains rather
    than strict LCS matching against a fixed target trace: the first shown
    step must combine two unconsumed reference raw values, and each following
    step must extend the previous step's verified result with another
    unconsumed raw value. k is the number of steps needed to reduce all
    reference raw values to one (estimated from decimal amounts in
    reference_raw_data)."""
    rewards = []
    for completion, ref_raw in zip(completions, reference_raw_data):
        thinking = extract_thinking(completion_text(completion))
        equations = _extract_equations(thinking)

        available = [_to_float(m) for m in _MONEY_RE.findall(ref_raw or "")]
        k = max(0, len(available) - 1)
        if k == 0:
            rewards.append(1.0)
            continue

        verified = None
        matched = 0
        for expr, stated in equations:
            if not _equation_holds(expr, stated):
                continue
            operands = _operands(expr)
            if len(operands) < 2:
                continue

            if verified is None:
                if _try_consume(available, operands):
                    matched += 1
                    verified = stated
            elif abs(operands[0] - verified) <= 0.01 and _try_consume(available, operands[1:]):
                matched += 1
                verified = stated

        rewards.append(min(1.0, matched / k))
    return rewards


REWARD_FUNCS = [answer_accuracy, grounding_quality, format_coherence, stepwise_reasoning]

DEFAULT_REWARD_WEIGHTS: dict[str, float] = {
    "answer_accuracy": 2.5,
    "grounding_quality": 1.0,
    "format_coherence": 0.25,
    "stepwise_reasoning": 0.75,
}


def reward_weights_list(weights: dict[str, float]) -> list[float]:
    return [weights[f.__name__] for f in REWARD_FUNCS]
