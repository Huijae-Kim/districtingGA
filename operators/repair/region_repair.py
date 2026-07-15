"""District-count repair for node encodings."""

from __future__ import annotations

import random

import networkx as nx
import numpy as np
from pymoo.core.repair import Repair


class RegionRepair(Repair):
    def __init__(self, adjacency, r, **kwargs):
        super().__init__(**kwargs)
        self.adjacency = adjacency
        self.r = r

    def find_region_sizes(self, arr):
        unique, counts = np.unique(arr, return_counts=True)
        return dict(zip(unique, counts))

    def find_neighbors(self, arr, idx):
        region_label = arr[idx]
        neighbors = set()
        for j in range(len(arr)):
            if self.adjacency[idx, j] and arr[j] != region_label:
                neighbors.add(arr[j])
        return list(neighbors)

    def _find_unused_label(self, arr):
        used = set(np.unique(arr).astype(int))
        for lab in range(1, self.r + 1):
            if lab not in used:
                return lab
        return None

    def _do(self, problem, X, **kwargs):
        X_repair = X.copy()
        n_ind, _ = X.shape

        for k in range(n_ind):
            arr = X_repair[k]
            region_sizes = self.find_region_sizes(arr)
            current_regions = list(region_sizes.keys())

            if len(current_regions) == self.r:
                X_repair[k] = arr
                continue

            if len(current_regions) > self.r:
                excess = len(current_regions) - self.r
                while excess > 0:
                    region_sizes = self.find_region_sizes(arr)
                    if len(region_sizes) <= self.r:
                        break

                    region_to_remove = min(region_sizes.items(), key=lambda x: x[1])[0]
                    indices_to_reassign = np.where(arr == region_to_remove)[0].tolist()

                    while indices_to_reassign:
                        progressed = False
                        for idx in list(indices_to_reassign):
                            neighbors = self.find_neighbors(arr, idx)
                            if neighbors:
                                arr[idx] = random.choice(neighbors)
                                indices_to_reassign.remove(idx)
                                progressed = True

                        if progressed:
                            continue

                        neighbor_labels = []
                        for idx in indices_to_reassign:
                            neighbor_labels.extend(self.find_neighbors(arr, idx))
                        if neighbor_labels:
                            vals, cnts = np.unique(np.array(neighbor_labels, dtype=int), return_counts=True)
                            best_label = int(vals[np.argmax(cnts)])
                            for idx in indices_to_reassign:
                                arr[idx] = best_label
                            indices_to_reassign.clear()
                            break

                        labels, counts = np.unique(arr[arr != region_to_remove], return_counts=True)
                        if labels.size > 0:
                            best_label = int(labels[np.argmax(counts)])
                            for idx in indices_to_reassign:
                                arr[idx] = best_label
                        indices_to_reassign.clear()

                    excess -= 1

                X_repair[k] = arr
                continue

            if len(current_regions) < self.r:
                deficit = self.r - len(current_regions)
                for _ in range(deficit):
                    region_sizes = self.find_region_sizes(arr)
                    cand_regions = [lab for lab, sz in region_sizes.items() if sz >= 2]
                    if not cand_regions:
                        break

                    target_label = random.choice(cand_regions)
                    nodes = np.where(arr == target_label)[0].tolist()

                    G_sub = nx.Graph()
                    G_sub.add_nodes_from(nodes)
                    for i in range(len(nodes)):
                        u = nodes[i]
                        for j in range(i + 1, len(nodes)):
                            v = nodes[j]
                            if self.adjacency[u, v] == 1:
                                G_sub.add_edge(u, v)

                    if G_sub.number_of_nodes() <= 1 or G_sub.number_of_edges() == 0:
                        break

                    root = random.choice(nodes)
                    T = nx.dfs_tree(G_sub, root)
                    T_edges = list(T.edges())
                    if not T_edges:
                        continue

                    cut_u, cut_v = random.choice(T_edges)
                    nodes_set = set(nodes)
                    comp_A = set(nx.descendants(T, cut_v)) | {cut_v}
                    comp_A &= nodes_set
                    comp_B = nodes_set - comp_A

                    new_label = self._find_unused_label(arr)
                    if new_label is None or len(comp_A) == 0 or len(comp_B) == 0:
                        continue
                    arr[list(comp_B)] = new_label

                X_repair[k] = arr

        return X_repair
