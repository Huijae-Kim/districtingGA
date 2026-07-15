from ._defaults import get_available_configurations, normalize_configuration_name
from .edge_overlap import build_configuration as build_edge_overlap_configuration
from .node_overlap import build_configuration as build_node_overlap_configuration
from .node_swap import build_configuration as build_node_swap_configuration
from .tree_cut import build_configuration as build_tree_cut_configuration


CONFIGURATION_BUILDERS = {
    "edge_overlap": build_edge_overlap_configuration,
    "node_overlap": build_node_overlap_configuration,
    "node_swap": build_node_swap_configuration,
    "tree_cut": build_tree_cut_configuration,
}


def build_configuration(name: str, *args, **kwargs):
    normalized = normalize_configuration_name(name)
    return CONFIGURATION_BUILDERS[normalized](*args, **kwargs)


__all__ = [
    "CONFIGURATION_BUILDERS",
    "build_configuration",
    "get_available_configurations",
    "normalize_configuration_name",
]
