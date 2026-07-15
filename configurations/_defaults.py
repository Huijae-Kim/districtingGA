from __future__ import annotations


CONFIGURATION_TO_LEGACY = {
    "node_overlap": "node-omega",
    "node_swap": "node-swarm",
    "tree_cut": "tree",
    "edge_overlap": "edge",
}


PARAM_TABLE = {
    "NSGA2": {
        "prob_c": {
            "node_overlap": 0.6,
            "node_swap": 0.6,
            "tree_cut": 0.8,
            "edge_overlap": 0.8,
        },
        "prob_m": {
            "node_overlap": 0.1,
            "node_swap": 0.2,
            "tree_cut": 0.2,
            "edge_overlap": 0.05,
        },
        "prob_n": {
            "node_overlap": None,
            "node_swap": None,
            "tree_cut": None,
            "edge_overlap": None,
        },
    },
    "SMS-EMOA": {
        "prob_c": {
            "node_overlap": 0.7,
            "node_swap": 0.7,
            "tree_cut": 0.7,
            "edge_overlap": 0.6,
        },
        "prob_m": {
            "node_overlap": 0.1,
            "node_swap": 0.1,
            "tree_cut": 0.1,
            "edge_overlap": 0.1,
        },
        "prob_n": {
            "node_overlap": None,
            "node_swap": None,
            "tree_cut": None,
            "edge_overlap": None,
        },
    },
    "MOEA/D": {
        "prob_c": {
            "node_overlap": 0.8,
            "node_swap": 0.9,
            "tree_cut": 0.8,
            "edge_overlap": 0.9,
        },
        "prob_m": {
            "node_overlap": 0.2,
            "node_swap": 0.2,
            "tree_cut": 0.2,
            "edge_overlap": 0.1,
        },
        "prob_n": {
            "node_overlap": 0.5,
            "node_swap": 0.9,
            "tree_cut": 0.7,
            "edge_overlap": 0.7,
        },
    },
    "NSGA3": {
        "prob_c": {
            "node_overlap": 0.6,
            "node_swap": 0.7,
            "tree_cut": 0.6,
            "edge_overlap": 0.6,
        },
        "prob_m": {
            "node_overlap": 0.2,
            "node_swap": 0.2,
            "tree_cut": 0.2,
            "edge_overlap": 0.1,
        },
        "prob_n": {
            "node_overlap": 0.0,
            "node_swap": 0.0,
            "tree_cut": 0.0,
            "edge_overlap": 0.0,
        },
    },
}


def normalize_configuration_name(name: str) -> str:
    candidate = name.strip().replace("-", "_")
    if candidate not in CONFIGURATION_TO_LEGACY:
        raise KeyError(f"Unknown configuration: {name}")
    return candidate


def get_available_configurations() -> tuple[str, ...]:
    return tuple(CONFIGURATION_TO_LEGACY.keys())


def resolve_default_parameters(algorithm: str | None, configuration: str) -> dict[str, float | None]:
    config_name = normalize_configuration_name(configuration)
    if algorithm is None:
        return {"prob_c": 0.9, "prob_m": 0.1, "prob_n": None}

    return {
        "prob_c": PARAM_TABLE[algorithm]["prob_c"][config_name],
        "prob_m": PARAM_TABLE[algorithm]["prob_m"][config_name],
        "prob_n": PARAM_TABLE[algorithm]["prob_n"][config_name],
    }
