"""District-count repair for edge encodings."""

from __future__ import annotations

import random

import networkx as nx
import numpy as np
from pymoo.core.repair import Repair

from ...core.edge_utils import decode_districts


class EdgeDistrictNumRepair(Repair):
    def __init__(self, target_idx, target_edge, nDistricts, **kwargs):
        super().__init__(**kwargs)
        self.target_idx = target_idx
        self.target_edge = target_edge
        self.nDistricts = nDistricts
        self.toomany = 0
        self.toofew = 0

    def _do(self, problem, X, **kwarg):
        n_individuals, _ = X.shape
        offsprings = X.copy()

        for k in range(n_individuals):
            chromosome = offsprings[k].copy()
            districts, _ = decode_districts(self.target_idx, self.target_edge, chromosome)
            cur_nDistricts = int(len(districts))

            if cur_nDistricts == self.nDistricts:
                offsprings[k] = chromosome
                continue

            if cur_nDistricts > self.nDistricts:
                self.toomany += 1
                for _ in range(cur_nDistricts - self.nDistricts):
                    dist, _ = decode_districts(self.target_idx, self.target_edge, chromosome)
                    comp_of = {}
                    for comp in dist:
                        for node in comp:
                            comp_of[node] = comp

                    inter_edges = []
                    weights = []
                    for idx, (u, v) in enumerate(self.target_edge):
                        if chromosome[idx] == 0:
                            cu = comp_of[u]
                            cv = comp_of[v]
                            if cu is cv:
                                continue
                            inter_edges.append(idx)
                            weights.append(1.0 / ((len(cu) + len(cv) + 1e-9) ** 2))

                    if not inter_edges:
                        break

                    p = np.array(weights, dtype=float)
                    p /= p.sum()
                    edge_index = np.random.choice(inter_edges, p=p)
                    chromosome = self.update_edge_merge(chromosome, edge_index)

            elif cur_nDistricts < self.nDistricts:
                self.toofew += 1
                for _ in range(self.nDistricts - cur_nDistricts):
                    dist, _ = decode_districts(self.target_idx, self.target_edge, chromosome)
                    cand = [d for d in dist if len(d) >= 2]
                    if not cand:
                        break

                    sizes = np.array([len(d) for d in cand], dtype=float)
                    probs = sizes / sizes.sum()
                    target_district = cand[np.random.choice(len(cand), p=probs)]

                    subgraph_edges = []
                    for idx, (u, v) in enumerate(self.target_edge):
                        if chromosome[idx] == 1 and (u in target_district and v in target_district):
                            subgraph_edges.append((u, v, idx))

                    G_sub = nx.Graph([(u, v) for u, v, _ in subgraph_edges])
                    if G_sub.number_of_edges() == 0:
                        break

                    root = random.choice(list(target_district))
                    T = nx.dfs_tree(G_sub, root)
                    T_edges = list(T.edges())
                    if not T_edges:
                        break

                    cut_u, cut_v = random.choice(T_edges)
                    comp_A = nx.descendants(T, cut_u)
                    comp_A.add(cut_u)
                    comp_B = set(target_district) - comp_A

                    for idx, (u, v) in enumerate(self.target_edge):
                        if chromosome[idx] == 1:
                            if (u in comp_A and v in comp_B) or (u in comp_B and v in comp_A):
                                chromosome[idx] = 0

            offsprings[k] = chromosome

        return offsprings

    def update_edge_merge(self, chromosome, edge_index):
        new = chromosome.copy()
        new[edge_index] = 1
        u, v = self.target_edge[edge_index]
        districts_old, _ = decode_districts(self.target_idx, self.target_edge, chromosome)

        comp_u_old = next((c for c in districts_old if u in c), {u})
        comp_v_old = next((c for c in districts_old if v in c), {v})

        for idx, (a, b) in enumerate(self.target_edge):
            if (a in comp_u_old and b in comp_v_old) or (a in comp_v_old and b in comp_u_old):
                new[idx] = 1

        return new
