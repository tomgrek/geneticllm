"""Fitness evaluation: test a prompt against task examples and score with LLM."""

from __future__ import annotations
import re
from dataclasses import dataclass
from typing import List
from config import MAX_TOKENS_EVAL, MAX_TOKENS_JUDGE
import llm


@dataclass
class TestCase:
    user_message: str   # the user turn sent to the candidate prompt
    criteria: str       # what a good response should satisfy (for the judge)


def evaluate(prompt: str, test_cases: List[TestCase]) -> float:
    """
    Run each test case against `prompt`, then ask a judge LLM to score each
    response 1-10.  Returns the mean score normalised to [0, 1].
    """
    scores: list[float] = []
    for tc in test_cases:
        # Step 1 — generate a response using the candidate prompt
        response = llm.complete(
            system=prompt,
            user=tc.user_message,
            max_tokens=MAX_TOKENS_EVAL,
            temperature=0.3,  # low temp for deterministic task execution
        )

        # Step 2 — judge the response
        judge_system = (
            "You are an impartial evaluator. "
            "Rate the following AI response on a scale from 1 (very poor) to 10 (excellent). "
            "Criteria: {criteria}\n"
            "Your entire reply must be a single integer digit, nothing else. Example: 7"
        ).format(criteria=tc.criteria)

        judge_user = (
            f"User request: {tc.user_message}\n\n"
            f"AI response:\n{response}\n\n"
            "Score (integer 1-10):"
        )

        raw = llm.complete(judge_system, judge_user, max_tokens=MAX_TOKENS_JUDGE, temperature=0.0)
        print(raw)
        # Accept "8", "Score: 8", "8/10", "8.5", etc.
        m = re.search(r'\b(10|[1-9](?:\.\d)?)\b', raw)
        if m:
            score = float(m.group(1))
            score = max(1.0, min(10.0, score))
        else:
            print(f"  [warn] judge returned unparseable response: {raw!r}")
            score = 5.0
        scores.append(score)

    return sum(scores) / (len(scores) * 10.0) if scores else 0.0
