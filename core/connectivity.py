from __future__ import annotations

from typing import Iterable

import networkx as nx
import numpy as np


def dfs(adj_matrix, v, visited):
    visited[v] = True
    for i in range(len(visited)):
        if adj_matrix[v, i] and not visited[i]:
            dfs(adj_matrix, i, visited)


def is_connected(adj_matrix):
    n = adj_matrix.shape[0]
    visited = [False] * n
    dfs(adj_matrix, 0, visited)
    return all(visited)


def check_continuity(y, adj):
    violation = 0
    for a in range(y.shape[1]):
        district_regions = np.where(y[:, a] == 1)[0]
        if len(district_regions) > 0:
            subgraph = adj[np.ix_(district_regions, district_regions)]
            if not is_connected(subgraph):
                violation += 1
    return violation


def cluster_nodes(labels: np.ndarray, k) -> np.ndarray:
    return np.nonzero(labels == k)[0]


def is_connected_subgraph(G: nx.Graph, nodes: Iterable[int]) -> bool:
    nodes = list(nodes)
    if len(nodes) <= 1:
        return True
    return nx.is_connected(G.subgraph(nodes))


def can_move_label(i: int, new_k, labels: np.ndarray, G: nx.Graph, forbid_empty_cluster: bool = True) -> bool:
    old_k = labels[i]
    if new_k == old_k:
        return False

    if forbid_empty_cluster:
        cnt_old = np.count_nonzero(labels == old_k)
        if cnt_old == 1:
            return False

    nodes_old = cluster_nodes(labels, old_k)
    nodes_old_wo_i = [u for u in nodes_old if u != i]
    if not is_connected_subgraph(G, nodes_old_wo_i):
        return False

    nodes_new = cluster_nodes(labels, new_k)
    if len(nodes_new) == 0:
        return False

    for nb in G.neighbors(i):
        if labels[nb] == new_k:
            return True

    return False
