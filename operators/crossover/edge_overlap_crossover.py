"""Edge overlap crossover operator."""

from __future__ import annotations

import random

import numpy as np
from pymoo.core.crossover import Crossover

from ...core.edge_utils import decode_districts


class EdgeOverlapCrossover(Crossover):
    def __init__(self, target_idx, target_edge, nDistricts, prob=0.9, n_parents=2, n_offspring=1):
        super().__init__(n_parents, n_offspring)
        self.target_idx = target_idx
        self.target_edge = target_edge
        self.predefined = nDistricts
        self.prob = prob

    def _do(self, problem, X, **kwargs):
        _, n_matings, n_var = X.shape
        Y = np.full((1, n_matings, n_var), -1, dtype=int)

        for i in range(n_matings):
            parent1 = X[0, i].copy()
            parent2 = X[1, i].copy()

            if np.random.random() > self.prob:
                Y[0, i, :] = parent1
                continue

            offspring = np.where(parent1 == parent2, parent1, -1)
            undecided_edges = [idx for idx, v in enumerate(offspring) if v == -1]

            while undecided_edges:
                edge_idx = self.select_from(undecided_edges)
                offspring = self.update_edge_crossover(
                    offspring, edge_idx, random.randint(0, 1)
                )
                undecided_edges = [idx for idx, v in enumerate(offspring) if v == -1]

            Y[0, i, :] = offspring

        return Y

    def update_edge_crossover(self, chromosome, edge_index, edge_value):
        new = chromosome.copy()
        new[edge_index] = edge_value

        _, node2comp = decode_districts(self.target_idx, self.target_edge, new)
        u, v = self.target_edge[edge_index]
        comp_u = node2comp.get(u, {u})
        comp_v = node2comp.get(v, {v})

        if edge_value == 1:
            merged = comp_u.union(comp_v)
            forbidden = set()
            for idx, (a, b) in enumerate(self.target_edge):
                if new[idx] == 0:
                    if a in merged and b not in merged:
                        forbidden |= node2comp.get(b, {b})
                    elif b in merged and a not in merged:
                        forbidden |= node2comp.get(a, {a})

            for idx, (a, b) in enumerate(self.target_edge):
                if new[idx] == -1:
                    if a in merged and b in merged:
                        new[idx] = 1
                    if (a in merged and b in forbidden) or (b in merged and a in forbidden):
                        new[idx] = 0
        else:
            for idx, (a, b) in enumerate(self.target_edge):
                if new[idx] == -1:
                    if (a in comp_u and b in comp_v) or (a in comp_v and b in comp_u):
                        new[idx] = 0

        return new

    def select_from(self, edge_list):
        return np.random.choice(edge_list)
