"""Adjacency-based sampling operators."""

from __future__ import annotations

import random

import numpy as np

from ...core.edge_utils import decode_districts


def EdgeAdjacentSampling(pop_size, r, target_idx, target_edge, seed_init=None):
    if seed_init is not None:
        random.seed(seed_init)

    def update_edge_sampling(chromosome, edge_index, edge_value, target_idx, target_edge, target_seed):
        new = chromosome.copy()
        new[edge_index] = edge_value
        districts, _ = decode_districts(target_idx, target_edge, new)
        u, v = target_edge[edge_index]
        comp_u = next((comp for comp in districts if u in comp), {u})
        comp_v = next((comp for comp in districts if v in comp), {v})

        if edge_value == 1:
            merged = comp_u.union(comp_v)
            external_nodes = set()
            for idx, (a, b) in enumerate(target_edge):
                if ((a in merged) ^ (b in merged)) and chromosome[idx] == 0:
                    external_nodes.add(a if b in merged else b)

            for idx, (a, b) in enumerate(target_edge):
                if a in merged and b in merged:
                    new[idx] = 1
                if ((a in merged and b in external_nodes) or (b in merged and a in external_nodes)) and chromosome[idx] == -1:
                    new[idx] = 0
                if ((a in merged and b in target_seed and b not in merged) or (b in merged and a in target_seed and a not in merged)) and chromosome[idx] == -1:
                    new[idx] = 0
        else:
            for idx, (a, b) in enumerate(target_edge):
                if (a in comp_u and b in comp_v) or (a in comp_v and b in comp_u):
                    new[idx] = 0
                elif ((a in comp_u and b in comp_u) or (a in comp_v and b in comp_v)) and new[idx] == -1:
                    new[idx] = 1

        return new

    population = np.zeros((pop_size, len(target_edge)), dtype=int)

    p = 0
    while p < pop_size:
        random_seed = random.sample(range(len(target_idx)), r)
        defined_nodes = random_seed.copy()
        chromosome = np.full(len(target_edge), -1, dtype=int)
        remained_edges_idx = list(range(len(target_edge)))

        for i in random_seed:
            for j in random_seed:
                for idx, (u, v) in enumerate(target_edge):
                    if (u == i and v == j) or (u == j and v == i):
                        chromosome[idx] = 0
                        if idx in remained_edges_idx:
                            remained_edges_idx.remove(idx)

        while len(remained_edges_idx) > 0:
            edge_idx_temp = random.choice(remained_edges_idx)
            u, v = target_edge[edge_idx_temp]
            if (chromosome[edge_idx_temp] == -1) and ((u in defined_nodes) ^ (v in defined_nodes)):
                chromosome = update_edge_sampling(chromosome, edge_idx_temp, 1, target_idx, target_edge, defined_nodes)
                remained_edges_idx = [idx for idx in remained_edges_idx if chromosome[idx] == -1]
                defined_nodes.append(u if v in defined_nodes else v)

        population[p] = chromosome
        p += 1

    return population


def AdjacentSampling(pop_size, n, r, target_adj):
    population = np.zeros((pop_size, n))

    for p in range(pop_size):
        li_code_yet = [i for i in range(n)]
        li_code_done = []
        dict_code_area = {}

        rand_area = random.sample(range(r), r)
        target_not_seed = random.sample(li_code_yet, r)
        for i in range(len(target_not_seed)):
            dict_code_area[target_not_seed[i]] = rand_area[i]
            li_code_done.append(target_not_seed[i])
            li_code_yet.remove(target_not_seed[i])

        while len(li_code_yet) > 0:
            random.shuffle(li_code_yet)
            for code in li_code_yet:
                neighbors = np.where(target_adj[code] == 1)[0]
                neighbors_done = [ne for ne in neighbors if ne in li_code_done]
                if len(neighbors_done) == 0:
                    li_code_yet.remove(code)
                    li_code_yet.append(code)
                else:
                    dict_code_area[code] = dict_code_area[random.choice(neighbors_done)]
                    li_code_done.append(code)
                    li_code_yet.remove(code)

        y = np.zeros((n), dtype=int)
        for i, a in dict_code_area.items():
            y[i] = int(a + 1)
        population[p] = y
    return population
