from __future__ import annotations

import random
from typing import Dict, List, Literal, Optional, Tuple

import networkx as nx
import numpy as np


def decode_tree_chromosome_to_components(chrom, helper):
    root = int(chrom[0])
    cuts = [int(v) for v in chrom[1:]]
    comps = helper.decode_components_by_cuts(root, cuts)
    return sorted(comps, key=lambda C: C[0] if len(C) > 0 else -1)


def tree_chromosomes_to_y_batch(X, helper, K):
    m = X.shape[0]
    n = helper.n
    Y = np.zeros((m, n, K), dtype=int)

    for i in range(m):
        comps = decode_tree_chromosome_to_components(X[i], helper)
        assert len(comps) == K, f"decoded components ({len(comps)}) != K({K})"
        for a, comp in enumerate(comps):
            Y[i, comp, a] = 1

    active_cnt = np.full((m,), K, dtype=int)
    return Y, active_cnt


def build_graph_from_adj(adj: np.ndarray) -> nx.Graph:
    n = adj.shape[0]
    G = nx.Graph()
    G.add_nodes_from(range(n))
    rows, cols = np.where(np.triu(adj, 1) == 1)
    G.add_edges_from(zip(rows.tolist(), cols.tolist()))
    if not nx.is_connected(G):
        raise ValueError("Adjacency must define a connected graph.")
    return G


def normalize_edges(edges: List[Tuple[int, int]]) -> List[Tuple[int, int]]:
    return [(min(u, v), max(u, v)) for (u, v) in edges]


def bfs_spanning_tree_edges(G: nx.Graph, root: int) -> List[Tuple[int, int]]:
    Tdir = nx.bfs_tree(G, source=root)
    T = nx.Graph()
    T.add_nodes_from(Tdir.nodes())
    T.add_edges_from(Tdir.to_undirected().edges())
    edges = normalize_edges(list(T.edges()))
    edges.sort()
    return edges


def random_spanning_tree_edges(G: nx.Graph, seed: Optional[int]) -> Tuple[int, List[Tuple[int, int]]]:
    rng = random.Random(seed)
    root = rng.randrange(G.number_of_nodes())
    T = nx.dfs_tree(G, source=root).to_undirected()
    edges = normalize_edges(list(T.edges()))
    edges.sort()
    return root, edges


def cut_tree_into_components(n: int, tree_edges: List[Tuple[int, int]], cut_ids: List[int]) -> List[List[int]]:
    T = nx.Graph()
    T.add_nodes_from(range(n))
    cut_set = set(cut_ids)
    for eid, (u, v) in enumerate(tree_edges):
        if eid not in cut_set:
            T.add_edge(u, v)
    return [sorted(list(C)) for C in nx.connected_components(T)]


def components_to_labels(n: int, comps: List[List[int]]) -> np.ndarray:
    comps_sorted = sorted(comps, key=lambda C: (len(C) == 0, C[0]))
    random.shuffle(comps_sorted)
    y = np.zeros(n, dtype=int)
    for k, nodes in enumerate(comps_sorted, start=1):
        for u in nodes:
            y[u] = k
    return y


def labels_to_edge_chromosome(y: np.ndarray, edges_norm: List[Tuple[int, int]]) -> np.ndarray:
    chrom = np.zeros(len(edges_norm), dtype=int)
    for i, (u, v) in enumerate(edges_norm):
        chrom[i] = 1 if y[u] == y[v] else 0
    return chrom


def tree_to_node_code(n: int, root: int, cut_ids: List[int], target_adj: np.ndarray) -> np.ndarray:
    G = build_graph_from_adj(target_adj)
    tree_edges = bfs_spanning_tree_edges(G, root)
    comps = cut_tree_into_components(n, tree_edges, cut_ids)
    return components_to_labels(n, comps)


def node_to_edge_code(y: np.ndarray, target_edge: List[Tuple[int, int]]) -> np.ndarray:
    edges_norm = normalize_edges(target_edge)
    return labels_to_edge_chromosome(y, edges_norm)


def repair_unique_cuts(cuts, n_edges):
    cuts = cuts.astype(int).copy()
    used = set()
    for i, v in enumerate(cuts):
        need_fix = (v in used) or (v < 0) or (v >= n_edges)
        if not need_fix:
            used.add(v)
            continue

        start = v
        if start < 0:
            start = 0
        elif start >= n_edges:
            start = n_edges - 1

        found = None
        for d in range(0, n_edges):
            left = start - d
            if left >= 0 and left not in used:
                found = left
                break
            right = start + d
            if right < n_edges and right not in used:
                found = right
                break

        if found is None:
            remaining = [u for u in range(n_edges) if u not in used]
            found = remaining[0]

        cuts[i] = found
        used.add(found)

    return cuts


class TreeEncodingHelper:
    def __init__(self, adj, seed):
        self.n = int(adj.shape[0])
        self.rng = random.Random(random.randint(0, 100) if seed is None else seed)

        G = nx.Graph()
        for i in range(self.n):
            for j in range(i + 1, self.n):
                if adj[i, j]:
                    G.add_edge(i, j)
        assert nx.is_connected(G), "Adjacency must define a connected graph."
        self.G = G

        self.tree_of = {}
        self.tree_edges_of = {}
        self.edge_id_of = {}
        self._precompute_all_roots()

    def _precompute_all_roots(self):
        for r in range(self.n):
            T_dir = nx.bfs_tree(self.G, source=r)
            T = nx.Graph()
            T.add_nodes_from(T_dir.nodes())
            T.add_edges_from(T_dir.to_undirected().edges())

            tree_edges = list(T.edges())
            eidx = {}
            for eid, (u, v) in enumerate(tree_edges):
                eidx[(u, v)] = eid
                eidx[(v, u)] = eid

            self.tree_of[r] = T
            self.tree_edges_of[r] = tree_edges
            self.edge_id_of[r] = eidx

    def decode_components_by_cuts(self, root: int, cut_ids: list[int]) -> list[list[int]]:
        T = self.tree_of[root].copy()
        for e_id in cut_ids:
            u, v = self.tree_edges_of[root][e_id]
            if T.has_edge(u, v):
                T.remove_edge(u, v)
        return [sorted(list(C)) for C in nx.connected_components(T)]

    def sample_one_label_vector(self, K: int) -> np.ndarray:
        root = self.rng.randrange(self.n)
        cut_ids = self.rng.sample(range(self.n - 1), k=K - 1)
        return np.array([root] + cut_ids, dtype=int)
