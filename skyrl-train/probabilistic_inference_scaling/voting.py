"""Symbolic-equivalence majority voting across a set of full responses/transcripts.

Shared between best_of_n.py's selection="majority" (self-consistency) and
run_particle_filtering.py's --num-chains ensemble aggregation across independent
particle-filtering chains: given several final answers for the same problem, "vote" on
which one to report by grouping them on whether their \\boxed{} answers are symbolically
equivalent (via experiments_prefix_free_rl.common, the same math_verify-backed checker used
for grading) rather than a naive string match -- otherwise "0.5" and "\\frac{1}{2}" would be
counted as different votes.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "experiments_prefix_free_rl"))
from common import extract_boxed_answer, is_correct  # noqa: E402


def group_by_answer(responses: list[str]) -> list[list[int]]:
    """Partitions indices into `responses` into groups whose extracted \\boxed{} answers are
    pairwise symbolically equivalent. A response with no extractable boxed answer forms its
    own singleton group (never matches anything else, including other unboxed responses).
    O(k^2) in len(responses) -- fine at particle/sample-budget scale (tens to low hundreds)."""
    answers = [extract_boxed_answer(r) for r in responses]
    groups: list[list[int]] = []
    for i, a in enumerate(answers):
        placed = False
        for g in groups:
            rep = answers[g[0]]
            if a is not None and rep is not None and is_correct(f"\\boxed{{{a}}}", rep):
                g.append(i)
                placed = True
                break
        if not placed:
            groups.append([i])
    return groups


def majority_index(responses: list[str]) -> int:
    """Index of a representative response from the largest answer-equivalence group. Ties
    (equally-sized groups) are broken by whichever group was formed first."""
    groups = group_by_answer(responses)
    best = max(groups, key=len)
    return best[0]
