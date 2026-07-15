from __future__ import annotations

import networkx as nx

from ..core.bundles import ConfigurationBundle
from ..core.tree_utils import normalize_edges
from ..operators.crossover import ContiguityPreservingCrossover
from ..operators.mutation import ContiguityPreservingMutation
from ..operators.sampling import NodeBasedSeeding
from ..problems.redistricting import NodeRedistrictingProblem
from ._defaults import CONFIGURATION_TO_LEGACY, resolve_default_parameters


NAME = "node_swap"


def build_configuration(instance, K: int, *, algorithm: str | None = None, seed: int = 0, tree_strategy: str = "bfs", cut_bias: str | None = None, prob_c: float | None = None, prob_m: float | None = None):
    defaults = resolve_default_parameters(algorithm, NAME)
    prob_c = defaults["prob_c"] if prob_c is None else prob_c
    prob_m = defaults["prob_m"] if prob_m is None else prob_m

    edges = normalize_edges(instance.edges)
    graph = nx.Graph(edges)

    return ConfigurationBundle(
        name=NAME,
        legacy_operator=CONFIGURATION_TO_LEGACY[NAME],
        representation="node",
        problem_name="NodeRedistrictingProblem",
        sampling_name="NodeBasedSeeding",
        crossover_name="ContiguityPreservingCrossover",
        mutation_name="ContiguityPreservingMutation",
        repair_name=None,
        problem=NodeRedistrictingProblem(instance, K),
        sampling=NodeBasedSeeding(instance.adj, edges, K, seed=seed, tree_strategy=tree_strategy, cut_bias=cut_bias),
        crossover=ContiguityPreservingCrossover(graph, prob=prob_c),
        mutation=ContiguityPreservingMutation(graph, prob=prob_m),
        repair=None,
        parameters={"prob_c": prob_c, "prob_m": prob_m, "prob_n": defaults["prob_n"]},
    )
