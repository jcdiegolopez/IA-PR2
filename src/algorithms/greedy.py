"""Greedy Best-First Search solver."""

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
    """Solve maze with Greedy Best-First Search using a heuristic."""
    heuristic_fn = heuristic or manhattan
    t0 = perf_counter()

    heap: list[tuple[float, int, Coord]] = []
    tie_breaker = 0
    heapq.heappush(heap, (heuristic_fn(start, goal), tie_breaker, start))

    visited: set[Coord] = {start}
    parents: dict[Coord, Coord | None] = {start: None}
    nodes_explored = 0

    found = False
    while heap:
        _, _, current = heapq.heappop(heap)
        nodes_explored += 1

        if current == goal:
            found = True
            break

        for neighbor in get_neighbors(grid, current):
            if neighbor in visited:
                continue
            visited.add(neighbor)
            parents[neighbor] = current
            tie_breaker += 1
            priority = heuristic_fn(neighbor, goal)
            heapq.heappush(heap, (priority, tie_breaker, neighbor))

    path: list[Coord] = _reconstruct_path(parents, goal) if found else []
    path_length = max(0, len(path) - 1)
    elapsed_ms = (perf_counter() - t0) * 1000.0

    return {
        "algorithm": "Greedy",
        "heuristic": getattr(heuristic_fn, "__name__", None),
        "path": path,
        "path_length": path_length,
        "nodes_explored": nodes_explored,
        "execution_time_ms": elapsed_ms,
        "branching_factor": 0.0,
        "solution_found": found,
    }
