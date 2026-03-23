"""Run orchestration for base and random simulation modes."""

from __future__ import annotations

import random
from copy import deepcopy

from src.algorithms import astar, bfs, dfs, greedy
from src.heuristics import euclidean, manhattan
from src.metrics import estimate_branching_factor, summarize_numeric

Grid = list[list[int]]
Coord = tuple[int, int]

ALGORITHM_SOLVERS = {
    "bfs": bfs.solve,
    "dfs": dfs.solve,
    "greedy": greedy.solve,
    "astar": astar.solve,
}

HEURISTIC_FUNCTIONS = {
    "euclidean": euclidean,
    "manhattan": manhattan,
}


def _selected_algorithms(algorithm: str) -> list[str]:
    if algorithm == "all":
        return ["bfs", "dfs", "greedy", "astar"]
    return [algorithm]


def _selected_heuristics(heuristic: str) -> list[str]:
    if heuristic == "both":
        return ["euclidean", "manhattan"]
    return [heuristic]


def _run_single(
    grid: Grid,
    start: Coord,
    goal: Coord,
    algorithm: str,
    heuristic_name: str | None,
) -> dict:
    solver = ALGORITHM_SOLVERS[algorithm]
    heuristic_fn = HEURISTIC_FUNCTIONS.get(heuristic_name) if heuristic_name else None

    result = solver(grid=grid, start=start, goal=goal, heuristic=heuristic_fn)
    result["branching_factor"] = estimate_branching_factor(
        nodes_explored=result["nodes_explored"],
        path_length=result["path_length"],
    )
    return result


def run_base_case(
    grid: Grid,
    start: Coord,
    goal: Coord,
    algorithm: str,
    heuristic: str,
) -> list[dict]:
    """Run selected algorithms for the fixed start cell from the maze."""
    results: list[dict] = []

    for algo_name in _selected_algorithms(algorithm):
        if algo_name in {"bfs", "dfs"}:
            results.append(_run_single(grid, start, goal, algo_name, None))
            continue

        for heuristic_name in _selected_heuristics(heuristic):
            results.append(_run_single(grid, start, goal, algo_name, heuristic_name))

    return results


def run_random_simulation(
    grid: Grid,
    goal: Coord,
    algorithm: str,
    heuristic: str,
    samples: int,
    seed: int = 42,
) -> dict:
    """Run selected algorithms from random free-cell starts."""
    walkable_cells: list[Coord] = [
        (r, c)
        for r, row in enumerate(grid)
        for c, value in enumerate(row)
        if value == 0
    ]

    if samples <= 0:
        raise ValueError("samples must be >= 1")
    if not walkable_cells:
        raise ValueError("No walkable cells available for random starts.")

    rng = random.Random(seed)
    sampled_starts = rng.sample(walkable_cells, k=min(samples, len(walkable_cells)))

    per_sample: list[dict] = []
    by_key: dict[str, list[dict]] = {}

    for idx, start in enumerate(sampled_starts, start=1):
        distance_to_goal = int(abs(start[0] - goal[0]) + abs(start[1] - goal[1]))
        sample_results = run_base_case(grid, start, goal, algorithm, heuristic)

        for item in sample_results:
            key = f"{item['algorithm']}_{item['heuristic']}"
            by_key.setdefault(key, []).append(item)

        per_sample.append(
            {
                "sample_id": idx,
                "start": [start[0], start[1]],
                "distance_to_goal": distance_to_goal,
                "results": deepcopy(sample_results),
            },
        )

    aggregated: dict[str, dict] = {}
    for key, items in by_key.items():
        path_lengths = [float(x["path_length"]) for x in items]
        nodes = [float(x["nodes_explored"]) for x in items]
        times = [float(x["execution_time_ms"]) for x in items]
        bfs = [float(x["branching_factor"]) for x in items]
        found = [1.0 if x["solution_found"] else 0.0 for x in items]

        path_mean, path_std = summarize_numeric(path_lengths)
        nodes_mean, nodes_std = summarize_numeric(nodes)
        times_mean, times_std = summarize_numeric(times)
        bf_mean, bf_std = summarize_numeric(bfs)
        opt_mean, _ = summarize_numeric(found)

        aggregated[key] = {
            "path_length_mean": path_mean,
            "path_length_std": path_std,
            "nodes_explored_mean": nodes_mean,
            "nodes_explored_std": nodes_std,
            "execution_time_ms_mean": times_mean,
            "execution_time_ms_std": times_std,
            "branching_factor_mean": bf_mean,
            "branching_factor_std": bf_std,
            "optimal_solution_rate": opt_mean,
        }

    return {
        "num_samples": len(sampled_starts),
        "per_sample": per_sample,
        "aggregated": aggregated,
    }
