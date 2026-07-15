from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class ConfigurationBundle:
    name: str
    legacy_operator: str
    representation: str
    problem_name: str
    sampling_name: str
    crossover_name: str
    mutation_name: str
    repair_name: str | None
    problem: object
    sampling: object
    crossover: object
    mutation: object
    repair: object | None
    parameters: dict[str, float | None] = field(default_factory=dict)
