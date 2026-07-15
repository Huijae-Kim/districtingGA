from __future__ import annotations

from typing import Dict, Iterable, Optional

import numpy as np
from pymoo.optimize import minimize

from ..configurations import build_configuration
from ..configurations._defaults import normalize_configuration_name, resolve_default_parameters
from .algorithms import build_algorithm


def run_single_configuration(
    configuration: str,
    *,
    algo: str,
    instance,
    K: int,
    pop_size: int = 100,
    n_offsprings: int = 100,
    n_gen: int = 100,
    num_trials: int = 5,
    seed_base: int = 0,
    tree_strategy: str = "bfs",
    cut_bias: str | None = None,
    save_history: bool = False,
    verbose: bool = False,
    prob_c: Optional[float] = None,
    prob_m: Optional[float] = None,
    prob_n: Optional[float] = None,
):
    configuration = normalize_configuration_name(configuration)
    defaults = resolve_default_parameters(algo, configuration)
    prob_c = defaults["prob_c"] if prob_c is None else prob_c
    prob_m = defaults["prob_m"] if prob_m is None else prob_m
    prob_n = defaults["prob_n"] if prob_n is None else prob_n

    results = []

    for trial_idx in range(num_trials):
        seed = seed_base + trial_idx
        bundle = build_configuration(
            configuration,
            instance,
            K,
            algorithm=algo,
            seed=seed,
            tree_strategy=tree_strategy,
            cut_bias=cut_bias,
            prob_c=prob_c,
            prob_m=prob_m,
        )
        algorithm = build_algorithm(
            algo,
            pop_size=pop_size,
            n_offsprings=n_offsprings,
            sampling=bundle.sampling,
            crossover=bundle.crossover,
            mutation=bundle.mutation,
            repair=bundle.repair,
            prob_n=prob_n,
        )
        res = minimize(
            bundle.problem,
            algorithm,
            ("n_gen", n_gen),
            seed=seed,
            save_history=save_history,
            verbose=verbose,
        )

        trial_out = {
            "exec_time": getattr(res, "exec_time", None),
            "opt_X": getattr(res, "X", None),
            "opt_F": getattr(res, "F", None),
            "his_X": None,
            "his_F": None,
        }

        if save_history and getattr(res, "history", None) is not None:
            his_X_list, his_F_list = [], []
            for h in res.history:
                pop = getattr(h, "pop", None)
                if pop is None and isinstance(h, dict):
                    pop = h.get("pop", None)
                if pop is None:
                    continue
                his_X_list.append(pop.get("X"))
                his_F_list.append(pop.get("F"))

            G = len(his_X_list)
            P = max(x.shape[0] for x in his_X_list) if G else 0
            D = his_X_list[0].shape[1] if G else 0
            his_X = np.full((G, P, D), np.nan, dtype=float)
            his_F = np.full((G, P, 2), np.nan, dtype=float)

            for g, (Xg, Fg) in enumerate(zip(his_X_list, his_F_list)):
                Pg = Xg.shape[0]
                his_X[g, :Pg, :] = Xg
                his_F[g, :Pg, :] = Fg

            trial_out["his_X"] = his_X
            trial_out["his_F"] = his_F

        results.append(trial_out)

    return {
        "param": {
            "algo": algo,
            "configuration": configuration,
            "pop_size": pop_size,
            "n_offsprings": n_offsprings,
            "prob_c": prob_c,
            "prob_m": prob_m,
            "prob_n": prob_n,
            "n_gen": n_gen,
            "num_trials": num_trials,
            "K": K,
            "n": len(instance.pop),
        },
        "res": results,
    }


def run_configuration_suite(
    *,
    configurations: Iterable[str],
    algo: str,
    instance,
    K: int,
    pop_size: int = 100,
    n_offsprings: int = 100,
    n_gen: int = 100,
    num_trials: int = 5,
    seed_base: int = 0,
    tree_strategy: str = "bfs",
    cut_bias: str | None = None,
    save_history: bool = False,
    verbose: bool = False,
) -> Dict[str, dict]:
    outputs = {}
    for configuration in configurations:
        name = normalize_configuration_name(configuration)
        outputs[name] = run_single_configuration(
            name,
            algo=algo,
            instance=instance,
            K=K,
            pop_size=pop_size,
            n_offsprings=n_offsprings,
            n_gen=n_gen,
            num_trials=num_trials,
            seed_base=seed_base,
            tree_strategy=tree_strategy,
            cut_bias=cut_bias,
            save_history=save_history,
            verbose=verbose,
        )
    return outputs


def collect_front_points(run_output: dict) -> np.ndarray:
    points = []
    for trial in run_output.get("res", []):
        front = trial.get("opt_F")
        if front is None:
            continue
        arr = np.asarray(front, dtype=float)
        if arr.size == 0:
            continue
        points.append(np.atleast_2d(arr))

    if not points:
        return np.empty((0, 2), dtype=float)

    return np.unique(np.vstack(points), axis=0)
