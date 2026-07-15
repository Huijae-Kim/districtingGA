"""Two-point crossover for tree encodings."""

from __future__ import annotations

import numpy as np
from pymoo.core.crossover import Crossover

from ...core.tree_utils import repair_unique_cuts


class TreeTwoPointCrossover(Crossover):
    def __init__(self, n_edges, prob=0.9, **kwargs):
        super().__init__(n_parents=2, n_offsprings=2, **kwargs)
        self.n_edges = int(n_edges)
        self.prob = float(prob)

    def _do(self, problem, X, **kwargs):
        _, n_matings, n_var = X.shape
        off = np.full((2, n_matings, n_var), -1, dtype=int)

        for k in range(n_matings):
            p1 = X[0, k].copy()
            p2 = X[1, k].copy()
            c1 = p1.copy()
            c2 = p2.copy()

            if (n_var > 2) and (np.random.random() < self.prob):
                i = np.random.randint(1, n_var)
                j = np.random.randint(1, n_var)
                l, r = sorted((i, j))
                c1[l : r + 1] = p2[l : r + 1]
                c2[l : r + 1] = p1[l : r + 1]

            c1[0] = p1[0]
            c2[0] = p2[0]
            c1[1:] = repair_unique_cuts(c1[1:], self.n_edges)
            c2[1:] = repair_unique_cuts(c2[1:], self.n_edges)

            off[0, k] = c1
            off[1, k] = c2

        return off
