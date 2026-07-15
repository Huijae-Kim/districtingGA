from __future__ import annotations

from pymoo.algorithms.moo.moead import MOEAD
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.algorithms.moo.nsga3 import NSGA3
from pymoo.algorithms.moo.sms import SMSEMOA
from pymoo.util.ref_dirs import get_reference_directions


def build_algorithm(
    algo: str,
    *,
    pop_size: int,
    n_offsprings: int,
    sampling,
    crossover,
    mutation,
    repair=None,
    prob_n: float | None = None,
):
    if algo == "NSGA2":
        return NSGA2(
            pop_size=pop_size,
            n_offsprings=n_offsprings,
            sampling=sampling,
            crossover=crossover,
            mutation=mutation,
            repair=repair,
            eliminate_duplicates=True,
        )

    if algo == "SMS-EMOA":
        return SMSEMOA(
            pop_size=pop_size,
            n_offsprings=n_offsprings,
            sampling=sampling,
            crossover=crossover,
            mutation=mutation,
            repair=repair,
            eliminate_duplicates=True,
        )

    ref_dirs = get_reference_directions("uniform", 2, n_partitions=max(pop_size - 1, 1))

    if algo == "NSGA3":
        return NSGA3(
            ref_dirs=ref_dirs,
            pop_size=pop_size,
            n_offsprings=n_offsprings,
            sampling=sampling,
            crossover=crossover,
            mutation=mutation,
            repair=repair,
            eliminate_duplicates=True,
        )

    if algo == "MOEA/D":
        n_neighbors = max(2, min(20, pop_size // 5 if pop_size >= 10 else pop_size))
        return MOEAD(
            ref_dirs=ref_dirs,
            n_neighbors=n_neighbors,
            prob_neighbor_mating=0.9 if prob_n is None else prob_n,
            sampling=sampling,
            crossover=crossover,
            mutation=mutation,
            repair=repair,
        )

    raise ValueError(f"Unsupported algorithm: {algo}")
