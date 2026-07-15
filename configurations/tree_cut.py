from __future__ import annotations

from ..core.bundles import ConfigurationBundle
from ..core.tree_utils import normalize_edges
from ..operators.crossover import TreeTwoPointCrossover
from ..operators.mutation import TreePointMutation
from ..operators.sampling import TreeBasedSeeding
from ..problems.redistricting import TreeRedistrictingProblem
from ._defaults import CONFIGURATION_TO_LEGACY, resolve_default_parameters


NAME = "tree_cut"


def build_configuration(instance, K: int, *, algorithm: str | None = None, seed: int = 0, tree_strategy: str = "bfs", cut_bias: str | None = None, prob_c: float | None = None, prob_m: float | None = None):
    defaults = resolve_default_parameters(algorithm, NAME)
    prob_c = defaults["prob_c"] if prob_c is None else prob_c
    prob_m = defaults["prob_m"] if prob_m is None else prob_m

    edges = normalize_edges(instance.edges)
    n_edges = len(instance.pop) - 1

    return ConfigurationBundle(
        name=NAME,
        legacy_operator=CONFIGURATION_TO_LEGACY[NAME],
        representation="tree",
        problem_name="TreeRedistrictingProblem",
        sampling_name="TreeBasedSeeding",
        crossover_name="TreeTwoPointCrossover",
        mutation_name="TreePointMutation",
        repair_name=None,
        problem=TreeRedistrictingProblem(instance, K, tree_strategy=tree_strategy),
        sampling=TreeBasedSeeding(instance.adj, edges, K, seed=seed, tree_strategy=tree_strategy, cut_bias=cut_bias),
        crossover=TreeTwoPointCrossover(n_edges=n_edges, prob=prob_c),
        mutation=TreePointMutation(n_edges=n_edges, prob=prob_m),
        repair=None,
        parameters={"prob_c": prob_c, "prob_m": prob_m, "prob_n": defaults["prob_n"]},
    )
