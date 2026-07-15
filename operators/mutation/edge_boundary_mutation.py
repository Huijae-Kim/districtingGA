"""Boundary mutation for edge encodings."""

from __future__ import annotations

import random

import numpy as np
from pymoo.core.mutation import Mutation

from ...core.edge_utils import decode_districts


class EdgeBoundaryMutation(Mutation):
    def __init__(self, target_idx, target_edge, prob=0.1, **kwargs):
        super().__init__(**kwargs)
        self.target_idx = target_idx
        self.target_edge = target_edge
        self.prob = prob

    def _do(self, problem, X, **kwargs):
        n_individuals, n_var = X.shape
        offsprings = X.copy()

        for k in range(n_individuals):
            chromosome = offsprings[k]
            edge_order = np.random.permutation(n_var)

            for edge_index in edge_order:
                if chromosome[edge_index] == 0 and np.random.rand() < self.prob:
                    chromosome = self.update_edge_mutation(chromosome, edge_index)

            offsprings[k] = chromosome

        return offsprings

    def update_edge_mutation(self, chromosome, edge_index):
        new = chromosome.copy()
        new[edge_index] = 1
        u, v = self.target_edge[edge_index]
        districts_old, _ = decode_districts(self.target_idx, self.target_edge, chromosome)

        comp_u_old = next((c for c in districts_old if u in c), {u})
        comp_v_old = next((c for c in districts_old if v in c), {v})

        if random.random() < 0.5:
            for idx, (a, b) in enumerate(self.target_edge):
                if (a == u and b in comp_v_old) or (b == u and a in comp_v_old):
                    new[idx] = 1
                elif (a == u and b in comp_u_old) or (b == u and a in comp_u_old):
                    new[idx] = 0
        else:
            for idx, (a, b) in enumerate(self.target_edge):
                if (a == v and b in comp_u_old) or (b == v and a in comp_u_old):
                    new[idx] = 1
                elif (a == v and b in comp_v_old) or (b == v and a in comp_v_old):
                    new[idx] = 0

        return new
