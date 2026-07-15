"""Point mutation for tree encodings."""

from __future__ import annotations

import numpy as np
from pymoo.core.mutation import Mutation

from ...core.tree_utils import repair_unique_cuts


class TreePointMutation(Mutation):
    def __init__(self, n_edges, prob=0.05, **kwargs):
        super().__init__(**kwargs)
        self.n_edges = int(n_edges)
        self.prob = float(prob)

    def _do(self, problem, X, **kwargs):
        n_individuals, n_var = X.shape
        off = X.copy()

        for k in range(n_individuals):
            off[k, 0] = X[k, 0]
            if (n_var > 1) and (np.random.random() < self.prob):
                idx = np.random.randint(1, n_var)
                off[k, idx] = np.random.randint(0, self.n_edges)
                off[k, 1:] = repair_unique_cuts(off[k, 1:], self.n_edges)
        return off
