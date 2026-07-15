"""Unified districting sampling operators."""

from __future__ import annotations

import random
from typing import Dict, Literal, Optional

import networkx as nx
import numpy as np
from pymoo.core.sampling import Sampling

from ...core.tree_utils import (
    bfs_spanning_tree_edges,
    build_graph_from_adj,
    components_to_labels,
    cut_tree_into_components,
    labels_to_edge_chromosome,
    normalize_edges,
    random_spanning_tree_edges,
)


class UnifiedDistrictingSampling(Sampling):
    def __init__(
        self,
        adj: np.ndarray,
        edges,
        r: int,
        representation: Literal["tree", "node", "edge"] = "node",
        seed: Optional[int] = None,
        tree_strategy: Literal["bfs", "random"] = "bfs",
        cut_bias: Optional[str] = None,
    ):
        super().__init__()
        self.adj = adj.astype(int)
        self.n = adj.shape[0]
        self.E_all = normalize_edges(edges)
        self.m = len(self.E_all)
        self.r = int(r)
        self.representation = representation
        self.seed = seed
        self.tree_strategy = tree_strategy
        self.cut_bias = cut_bias

        self.G = build_graph_from_adj(self.adj)
        self.rng = random.Random(seed)

        if not (2 <= self.r <= self.n):
            raise ValueError("r must be in [2, n].")

        self.level_cache: Dict[int, Dict[tuple[int, int], int]] = {}

    def _edge_levels_from_root(self, root: int, tree_edges):
        if root in self.level_cache:
            return self.level_cache[root]

        dist = nx.single_source_shortest_path_length(self.G, root)
        level_of_edge = {}
        for (u, v) in tree_edges:
            level_of_edge[(u, v)] = max(dist[u], dist[v])
        self.level_cache[root] = level_of_edge
        return level_of_edge

    def _draw_tree(self):
        if self.tree_strategy == "bfs":
            root = self.rng.randrange(self.n)
            tree_edges = bfs_spanning_tree_edges(self.G, root)
        elif self.tree_strategy == "random":
            root, tree_edges = random_spanning_tree_edges(self.G, seed=self.rng.randrange(10**9))
        else:
            raise ValueError("tree_strategy must be 'bfs' or 'random'.")
        return root, tree_edges

    def _choose_cuts(self, root: int, tree_edges):
        mT = len(tree_edges)
        k = self.r - 1

        if self.cut_bias is None:
            return self.rng.sample(range(mT), k=k)

        levels = self._edge_levels_from_root(root, tree_edges)
        lvl_arr = np.array([levels[e] for e in tree_edges], dtype=float)
        if self.cut_bias == "deep-first":
            w = lvl_arr - lvl_arr.min() + 1.0
        elif self.cut_bias == "shallow-first":
            w = lvl_arr.max() - lvl_arr + 1.0
        else:
            raise ValueError("cut_bias must be None | 'deep-first' | 'shallow-first'.")

        w = w / w.sum()
        rng = np.random.default_rng(self.rng.randrange(10**9))
        return list(rng.choice(mT, size=k, replace=False, p=w))

    def _do(self, problem, n_samples, **kwargs):
        if self.representation == "node":
            X = np.zeros((n_samples, self.n), dtype=int)
        elif self.representation == "edge":
            X = np.zeros((n_samples, self.m), dtype=int)
        elif self.representation == "tree":
            X = np.zeros((n_samples, self.r), dtype=int)
        else:
            raise ValueError("representation must be 'tree' | 'node' | 'edge'.")

        for i in range(n_samples):
            root, tree_edges = self._draw_tree()
            mT = len(tree_edges)
            cut_ids = self._choose_cuts(root, tree_edges)
            comps = cut_tree_into_components(self.n, tree_edges, cut_ids)
            if len(comps) != self.r:
                used = set()
                fixed = []
                for v in cut_ids:
                    if v not in used and 0 <= v < mT:
                        used.add(v)
                        fixed.append(v)
                for _ in range(self.r - 1 - len(fixed)):
                    for cand in range(mT):
                        if cand not in used:
                            used.add(cand)
                            fixed.append(cand)
                            break
                cut_ids = sorted(fixed[: self.r - 1])
                comps = cut_tree_into_components(self.n, tree_edges, cut_ids)
                if len(comps) != self.r:
                    cut_ids = list(np.linspace(0, mT - 1, self.r, endpoint=False, dtype=int))[1:]
                    comps = cut_tree_into_components(self.n, tree_edges, cut_ids)
                    assert len(comps) == self.r, "Cut repair failed to produce r components."

            y = components_to_labels(self.n, comps)

            if self.representation == "node":
                X[i] = y
            elif self.representation == "edge":
                X[i] = labels_to_edge_chromosome(y, self.E_all)
            else:
                out_vec = np.zeros(self.r, dtype=int)
                out_vec[0] = root
                out_vec[1:] = np.array(sorted(cut_ids), dtype=int)
                X[i] = out_vec

        return X


class NodeBasedSeeding(UnifiedDistrictingSampling):
    def __init__(self, adj, edges, r, seed=None, tree_strategy="bfs", cut_bias=None):
        super().__init__(adj, edges, r, representation="node", seed=seed, tree_strategy=tree_strategy, cut_bias=cut_bias)


class EdgeBasedSeeding(UnifiedDistrictingSampling):
    def __init__(self, adj, edges, r, seed=None, tree_strategy="bfs", cut_bias=None):
        super().__init__(adj, edges, r, representation="edge", seed=seed, tree_strategy=tree_strategy, cut_bias=cut_bias)


class TreeBasedSeeding(UnifiedDistrictingSampling):
    def __init__(self, adj, edges, r, seed=None, tree_strategy="bfs", cut_bias=None):
        super().__init__(adj, edges, r, representation="tree", seed=seed, tree_strategy=tree_strategy, cut_bias=cut_bias)
