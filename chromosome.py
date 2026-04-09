"""A Chromosome is a candidate system prompt for some task."""

from __future__ import annotations
import random
import textwrap
from config import MAX_TOKENS_OPS
import llm


class Chromosome:
    def __init__(self, prompt: str, fitness: float = 0.0):
        self.prompt   = prompt.strip()
        self.fitness  = fitness

    # ------------------------------------------------------------------
    # Genetic operators
    # ------------------------------------------------------------------

    def crossover(self, other: Chromosome) -> Chromosome:
        """Produce a child by asking the LLM to intelligently merge two prompts."""
        system = (
            "You are an expert prompt engineer. "
            "Given two system prompts (Parent A and Parent B), produce a single "
            "child prompt that combines the best ideas and phrasing from both. "
            "Return ONLY the new prompt text, no explanations, no labels."
        )
        user = (
            f"Parent A:\n{self.prompt}\n\n"
            f"Parent B:\n{other.prompt}"
        )
        child_text = llm.complete(system, user, max_tokens=MAX_TOKENS_OPS, temperature=0.8)
        if not child_text.strip():
            return Chromosome(self.prompt)  # fallback to parent A
        return Chromosome(child_text)

    def mutate(self) -> Chromosome:
        """Produce a slightly varied version of this prompt."""
        strategy = random.choice([
            "Rephrase one instruction to make it clearer or more specific.",
            "Add one new concrete instruction that reinforces the goal.",
            "Remove or condense any redundant parts.",
            "Reorder the instructions to improve logical flow.",
        ])
        system = (
            "You are an expert prompt engineer. "
            "Apply the following edit to the given system prompt and return ONLY the "
            f"revised prompt text, no explanations, no labels.\nEdit: {strategy}"
        )
        user = self.prompt
        mutated_text = llm.complete(system, user, max_tokens=MAX_TOKENS_OPS, temperature=0.9)
        if not mutated_text.strip():
            return Chromosome(self.prompt)  # fallback to original
        return Chromosome(mutated_text)

    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        short = textwrap.shorten(self.prompt, width=60)
        return f"Chromosome(fitness={self.fitness:.3f}, prompt={short!r})"
