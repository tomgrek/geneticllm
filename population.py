"""Population management: selection, elitism, and generation stepping."""

from __future__ import annotations
import random
from typing import List
from chromosome import Chromosome
from config import ELITE_COUNT, TOURNAMENT_SIZE, MUTATION_RATE


class Population:
    def __init__(self, individuals: List[Chromosome]):
        self.individuals = individuals

    @property
    def size(self) -> int:
        return len(self.individuals)

    def best(self) -> Chromosome:
        return max(self.individuals, key=lambda c: c.fitness)

    def tournament_select(self) -> Chromosome:
        """Pick the fittest from a random sample (tournament selection)."""
        pool = random.sample(self.individuals, min(TOURNAMENT_SIZE, self.size))
        return max(pool, key=lambda c: c.fitness)

    def next_generation(self) -> Population:
        """
        Build the next generation:
          1. Elites pass through unchanged.
          2. Remaining slots filled by crossover + optional mutation.
        """
        sorted_pop = sorted(self.individuals, key=lambda c: c.fitness, reverse=True)
        elites = sorted_pop[:ELITE_COUNT]

        offspring: list[Chromosome] = list(elites)
        while len(offspring) < self.size:
            parent_a = self.tournament_select()
            parent_b = self.tournament_select()
            child = parent_a.crossover(parent_b)
            if random.random() < MUTATION_RATE:
                child = child.mutate()
            offspring.append(child)

        return Population(offspring)
