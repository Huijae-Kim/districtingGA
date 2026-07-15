"""Node overlap crossover operator."""

from __future__ import annotations

from collections import deque

import numpy as np
from pymoo.core.crossover import Crossover


class OverlapCrossover(Crossover):
    def __init__(self, adjacency, prob=0.9, **kwargs):
        super().__init__(n_parents=2, n_offsprings=1, **kwargs)
        self.n_parents = 2
        self.n_offsprings = 1
        self.prob = prob
        self.adjacency = adjacency

    def _next_unused_label(self, arr: np.ndarray) -> int:
        used = set(np.unique(arr).astype(int))
        lab = 1
        while lab in used:
            lab += 1
        return lab

    def relabel_connected_nodes(self, arr: np.ndarray) -> np.ndarray:
        n = len(arr)
        visited = np.zeros(n, dtype=bool)
        comp_id = np.full(n, -1, dtype=int)
        cur_comp = 0

        for i in range(n):
            if not visited[i]:
                q = deque([i])
                visited[i] = True
                comp_id[i] = cur_comp
                base_val = arr[i]
                while q:
                    u = q.popleft()
                    for v in range(n):
                        if self.adjacency[u, v] and not visited[v] and arr[v] == base_val:
                            visited[v] = True
                            comp_id[v] = cur_comp
                            q.append(v)
                cur_comp += 1

        C = cur_comp
        if C <= 0:
            return np.ones_like(arr, dtype=int)

        perm = np.arange(1, C + 1)
        np.random.shuffle(perm)
        return perm[comp_id].astype(int)

    def _do(self, problem, X, **kwargs):
        _, n_matings, n_var = X.shape
        offsprings = np.full((1, n_matings, n_var), -1, dtype=int)

        for k in range(n_matings):
            parent1 = X[0, k].copy()
            parent2 = X[1, k].copy()

            if np.random.random() > self.prob:
                offsprings[0, k] = parent1
                continue

            unique_regions = np.unique(parent1)
            chosen_region = np.random.choice(unique_regions)
            indices = np.where(parent1 == chosen_region)[0]

            child = parent2.copy()
            new_label = self._next_unused_label(child)
            child[indices] = new_label
            offsprings[0, k] = self.relabel_connected_nodes(child)

        return offsprings
