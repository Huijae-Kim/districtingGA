from __future__ import annotations

from typing import Iterable

import numpy as np


def decode_districts(V, E, chromosome):
    adj = {v: [] for v in V}
    incident_vals = {v: [] for v in V}

    for idx, (u, v) in enumerate(E):
        val = int(chromosome[idx])
        incident_vals[u].append(val)
        incident_vals[v].append(val)

        if val == 1:
            adj[u].append(v)
            adj[v].append(u)

    visited = set()
    districts = []

    for v in V:
        if v in visited:
            continue

        if adj[v]:
            stack = [v]
            comp = set()
            while stack:
                node = stack.pop()
                if node in visited:
                    continue
                visited.add(node)
                comp.add(node)
                for nei in adj[node]:
                    if nei not in visited:
                        stack.append(nei)
            districts.append(comp)

    for v in V:
        if v in visited:
            continue

        vals = incident_vals[v]
        if not vals or all(val == 0 for val in vals):
            districts.append({v})
            visited.add(v)

    node2comp = {}
    for comp in districts:
        for node in comp:
            node2comp[node] = comp

    return districts, node2comp


def districts_to_matrix(districts, V, transpose: bool = False):
    n = len(V)
    m = len(V)
    idx_map = {v: i for i, v in enumerate(V)}
    if not transpose:
        mat = np.zeros((m, n), dtype=int)
        for di, comp in enumerate(districts):
            for node in comp:
                j = idx_map.get(node)
                if j is not None:
                    mat[di, j] = 1
    else:
        mat = np.zeros((n, m), dtype=int)
        for di, comp in enumerate(districts):
            for node in comp:
                i = idx_map.get(node)
                if i is not None:
                    mat[i, di] = 1
    return mat


def decode_districts_from_edge_chromosome(V, E, chromosome):
    if len(E) != len(chromosome):
        raise ValueError("len(E) must match chromosome length")

    adj = {v: [] for v in V}
    incident_ones = {v: 0 for v in V}

    for idx, (u, v) in enumerate(E):
        val = int(chromosome[idx])
        if val == 1:
            adj[u].append(v)
            adj[v].append(u)
            incident_ones[u] += 1
            incident_ones[v] += 1

    visited = set()
    districts = []

    for v in V:
        if v in visited:
            continue
        if adj[v]:
            stack = [v]
            comp = set()
            while stack:
                node = stack.pop()
                if node in visited:
                    continue
                visited.add(node)
                comp.add(node)
                for nei in adj[node]:
                    if nei not in visited:
                        stack.append(nei)
            districts.append(comp)

    for v in V:
        if v in visited:
            continue
        if incident_ones[v] == 0:
            districts.append({v})
            visited.add(v)

    return districts
