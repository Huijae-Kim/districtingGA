"""Contiguity-preserving mutation for node encodings."""

from __future__ import annotations

from typing import Optional

import networkx as nx
import numpy as np
from pymoo.core.mutation import Mutation

from ...core.connectivity import can_move_label


class ContiguityPreservingMutation(Mutation):
    def __init__(
        self,
        G: nx.Graph,
        prob: float = 0.05,
        forbid_empty_cluster: bool = True,
        rng: Optional[np.random.Generator] = None,
    ):
        super().__init__()
        self.G = G
        self.prob = prob
        self.forbid_empty_cluster = forbid_empty_cluster
        self.rng = np.random.default_rng() if rng is None else rng

    def _do(self, problem, X, **kwargs):
        Y = X.copy()
        n_ind, n_var = Y.shape

        for r in range(n_ind):
            labels = Y[r]
            mask = self.rng.random(n_var) < self.prob
            idxs = np.nonzero(mask)[0]

            for i in idxs:
                k = labels[i]
                neighbor_labels = {labels[j] for j in self.G.neighbors(i) if labels[j] != k}
                if not neighbor_labels:
                    continue

                A = list(neighbor_labels)
                self.rng.shuffle(A)

                for new_k in A:
                    if can_move_label(i, new_k, labels, self.G, self.forbid_empty_cluster):
                        labels[i] = new_k
                        break

            Y[r] = labels

        return Y
