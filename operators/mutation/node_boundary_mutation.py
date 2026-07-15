"""Boundary mutation for node encodings."""

from __future__ import annotations

import numpy as np
from pymoo.core.mutation import Mutation


class BoundaryMutation(Mutation):
    def __init__(self, adjacency, prob=0.05, **kwargs):
        super().__init__(**kwargs)
        self.adjacency = adjacency
        self.prob = prob

    def find_boundary_indices(self, arr):
        n = len(arr)
        boundary_indices = []
        for i in range(n):
            region = arr[i]
            for j in range(n):
                if self.adjacency[i, j] and arr[j] != region:
                    boundary_indices.append(i)
                    break
        return np.unique(boundary_indices)

    def _do(self, problem, X, **kwargs):
        n_individuals, n_var = X.shape
        offsprings = X.copy()

        for k in range(n_individuals):
            arr = offsprings[k]
            boundary_indices = self.find_boundary_indices(arr)
            for idx in boundary_indices:
                if np.random.random() < self.prob:
                    neighbors = [j for j in range(n_var) if self.adjacency[idx, j] and arr[j] != arr[idx]]
                    if neighbors:
                        arr[idx] = arr[np.random.choice(neighbors)]
            offsprings[k] = arr

        return offsprings
