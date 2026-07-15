from __future__ import annotations

from ..core.instances import RedistrictingInstance, load_redistricting_instance
from ..core.legacy import load_redistricting_module


_module = load_redistricting_module()

NodeRedistrictingProblem = _module.NodeRedistrictingProblem
EdgeRedistrictingProblem = _module.EdgeRedistrictingProblem
TreeRedistrictingProblem = _module.TreeRedistrictingProblem


def build_redistricting_problem(representation: str, instance: RedistrictingInstance, K: int, **kwargs):
    if representation == "node":
        return NodeRedistrictingProblem(instance, K, **kwargs)
    if representation == "edge":
        return EdgeRedistrictingProblem(instance, K, **kwargs)
    if representation == "tree":
        return TreeRedistrictingProblem(instance, K, **kwargs)
    raise KeyError(f"Unknown redistricting representation: {representation}")
