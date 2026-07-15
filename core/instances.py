from __future__ import annotations

from .legacy import load_redistricting_module


_module = load_redistricting_module()

RedistrictingInstance = _module.RedistrictingInstance
build_rook_adjacency_strtree = _module.build_rook_adjacency_strtree
extract_edges_from_adjacency = _module.extract_edges_from_adjacency
load_redistricting_instance = _module.load_nhgis_state_instance

__all__ = [
    "RedistrictingInstance",
    "build_rook_adjacency_strtree",
    "extract_edges_from_adjacency",
    "load_redistricting_instance",
]
