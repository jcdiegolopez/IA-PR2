"""A* Search solver."""

from __future__ import annotations

import heapq
from time import perf_counter

from src.heuristics import manhattan
from src.maze import get_neighbors

Grid = list[list[int]]
Coord = tuple[int, int]


def _reconstruct_path(parents: dict[Coord, Coord | None], goal: Coord) -> list[Coord]:
    """Reconstruct path from parent map."""
    path: list[Coord] = []
    cursor: Coord | None = goal
    while cursor is not None:
        path.append(cursor)
        cursor = parents[cursor]
    path.reverse()
    return path


def solve(
    grid: Grid,
    start: Coord,
    goal: Coord,
    heuristic=None,
) -> dict:
    """Solve maze with A* using the provided heuristic function."""
    heuristic_fn = heuristic or manhattan
    t0 = perf_counter()

    heap: list[tuple[float, int, Coord]] = []
    tie_breaker = 0
    g_score: dict[Coord, float] = {start: 0.0}
    f_score_start = heuristic_fn(start, goal)
    heapq.heappush(heap, (f_score_start, tie_breaker, start))

    closed: set[Coord] = set()
    parents: dict[Coord, Coord | None] = {start: None}
    nodes_explored = 0

    found = False
    while heap:
        _, _, current = heapq.heappop(heap)
        if current in closed:
            continue

        closed.add(current)
        nodes_explored += 1

        if current == goal:
            found = True
            break

        current_g = g_score[current]
        for neighbor in get_neighbors(grid, current):
            tentative_g = current_g + 1.0
            if neighbor in closed and tentative_g >= g_score.get(neighbor, float("inf")):
                continue

            if tentative_g < g_score.get(neighbor, float("inf")):
                parents[neighbor] = current
                g_score[neighbor] = tentative_g
                tie_breaker += 1
                f_score = tentative_g + heuristic_fn(neighbor, goal)
                heapq.heappush(heap, (f_score, tie_breaker, neighbor))

    path: list[Coord] = _reconstruct_path(parents, goal) if found else []
    path_length = max(0, len(path) - 1)
    elapsed_ms = (perf_counter() - t0) * 1000.0

    return {
        "algorithm": "A*",
        "heuristic": getattr(heuristic_fn, "__name__", None),
        "path": path,
        "path_length": path_length,
        "nodes_explored": nodes_explored,
        "execution_time_ms": elapsed_ms,
        "branching_factor": 0.0,
        "solution_found": found,
    }
