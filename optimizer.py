"""Main genetic algorithm loop."""

from __future__ import annotations
from typing import List
from chromosome import Chromosome
from population import Population
from fitness import TestCase, evaluate
from config import GENERATIONS, POPULATION_SIZE
import logging

log = logging.getLogger(__name__)


def run(
    seed_prompts: List[str],
    test_cases: List[TestCase],
    generations: int = GENERATIONS,
    verbose: bool = True,
) -> Chromosome:
    """
    Evolve system prompts using a genetic algorithm guided by LLM fitness.

    Args:
        seed_prompts:  Starting population (padded / trimmed to POPULATION_SIZE).
        test_cases:    Task examples used to score each candidate.
        generations:   Number of GA generations to run.
        verbose:       Print progress to stdout.

    Returns:
        The best Chromosome found.
    """
    # --- build initial population -------------------------------------------
    individuals: list[Chromosome] = [Chromosome(p) for p in seed_prompts]

    # pad with mutated copies of seeds if we don't have enough
    while len(individuals) < POPULATION_SIZE:
        base = individuals[len(individuals) % len(seed_prompts)]
        individuals.append(base.mutate())

    individuals = individuals[:POPULATION_SIZE]
    pop = Population(individuals)

    # --- evaluate seed generation -------------------------------------------
    _score_population(pop, test_cases, generation=0, verbose=verbose)

    # --- generational loop ---------------------------------------------------
    for gen in range(1, generations + 1):
        pop = pop.next_generation()
        _score_population(pop, test_cases, generation=gen, verbose=verbose)

    return pop.best()


def _score_population(
    pop: Population,
    test_cases: list[TestCase],
    generation: int,
    verbose: bool,
) -> None:
    for i, individual in enumerate(pop.individuals):
        if individual.fitness == 0.0:   # skip elites already scored
            individual.fitness = evaluate(individual.prompt, test_cases)
        if verbose:
            short = individual.prompt[:55].replace("\n", " ")
            print(f"  Gen {generation:02d}  [{i+1}/{pop.size}]  "
                  f"fitness={individual.fitness:.3f}  prompt={short!r}...")

    best = pop.best()
    if verbose:
        print(f"─── Generation {generation} best: fitness={best.fitness:.3f}\n")
