"""Contiguity-preserving node swap crossover operator."""

from __future__ import annotations

from typing import Optional

import networkx as nx
import numpy as np
from pymoo.core.crossover import Crossover

from ...core.connectivity import can_move_label


class ContiguityPreservingCrossover(Crossover):
    def __init__(
        self,
        G: nx.Graph,
        prob=0.9,
        forbid_empty_cluster: bool = True,
        rng: Optional[np.random.Generator] = None,
    ):
        super().__init__(2, 2)
        self.G = G
        self.prob = prob
        self.forbid_empty_cluster = forbid_empty_cluster
        self.rng = np.random.default_rng() if rng is None else rng

    def _do(self, problem, X, **kwargs):
        _, n_matings, n_var = X.shape
        off = np.empty_like(X)

        for m in range(n_matings):
            p1 = X[0, m].astype(X.dtype, copy=True)
            p2 = X[1, m].astype(X.dtype, copy=True)
            c1 = p1.copy()
            c2 = p2.copy()

            if np.random.random() > self.prob:
                off[0, m] = c1
                off[1, m] = c2
                continue

            cp = int(self.rng.integers(0, n_var))
            order = list(range(cp, n_var)) + list(range(0, cp))

            for i in order:
                k1 = c1[i]
                k2 = c2[i]

                if can_move_label(i, k2, c1, self.G, self.forbid_empty_cluster):
                    c1[i] = k2

                if can_move_label(i, k1, c2, self.G, self.forbid_empty_cluster):
                    c2[i] = k1

            off[0, m] = c1
            off[1, m] = c2

        return off
