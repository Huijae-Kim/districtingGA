from __future__ import annotations

from ..core.bundles import ConfigurationBundle
from ..core.tree_utils import normalize_edges
from ..operators.crossover import EdgeOverlapCrossover
from ..operators.mutation import EdgeBoundaryMutation
from ..operators.repair import EdgeDistrictNumRepair
from ..operators.sampling import EdgeBasedSeeding
from ..problems.redistricting import EdgeRedistrictingProblem
from ._defaults import CONFIGURATION_TO_LEGACY, resolve_default_parameters


NAME = "edge_overlap"


def build_configuration(instance, K: int, *, algorithm: str | None = None, seed: int = 0, tree_strategy: str = "bfs", cut_bias: str | None = None, prob_c: float | None = None, prob_m: float | None = None):
    defaults = resolve_default_parameters(algorithm, NAME)
    prob_c = defaults["prob_c"] if prob_c is None else prob_c
    prob_m = defaults["prob_m"] if prob_m is None else prob_m

    edges = normalize_edges(instance.edges)
    nodes = list(range(len(instance.pop)))

    return ConfigurationBundle(
        name=NAME,
        legacy_operator=CONFIGURATION_TO_LEGACY[NAME],
        representation="edge",
        problem_name="EdgeRedistrictingProblem",
        sampling_name="EdgeBasedSeeding",
        crossover_name="EdgeOverlapCrossover",
        mutation_name="EdgeBoundaryMutation",
        repair_name="EdgeDistrictNumRepair",
        problem=EdgeRedistrictingProblem(instance, K),
        sampling=EdgeBasedSeeding(instance.adj, edges, K, seed=seed, tree_strategy=tree_strategy, cut_bias=cut_bias),
        crossover=EdgeOverlapCrossover(nodes, edges, K, prob=prob_c),
        mutation=EdgeBoundaryMutation(nodes, edges, prob=prob_m),
        repair=EdgeDistrictNumRepair(nodes, edges, K),
        parameters={"prob_c": prob_c, "prob_m": prob_m, "prob_n": defaults["prob_n"]},
    )
