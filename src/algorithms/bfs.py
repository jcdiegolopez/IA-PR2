"""Breadth-First Search solver."""

from __future__ import annotations

from collections import deque
from time import perf_counter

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
    """Solve maze with BFS and return contract-compatible metrics dict."""
    del heuristic
    t0 = perf_counter()

    frontier: deque[Coord] = deque([start])
    visited: set[Coord] = {start}
    parents: dict[Coord, Coord | None] = {start: None}
    nodes_explored = 0

    found = False
    while frontier:
        current = frontier.popleft()
        nodes_explored += 1

        if current == goal:
            found = True
            break

        for neighbor in get_neighbors(grid, current):
            if neighbor in visited:
                continue
            visited.add(neighbor)
            parents[neighbor] = current
            frontier.append(neighbor)

    path: list[Coord] = _reconstruct_path(parents, goal) if found else []
    path_length = max(0, len(path) - 1)
    elapsed_ms = (perf_counter() - t0) * 1000.0

    return {
        "algorithm": "BFS",
        "heuristic": None,
        "path": path,
        "path_length": path_length,
        "nodes_explored": nodes_explored,
        "execution_time_ms": elapsed_ms,
        "branching_factor": 0.0,
        "solution_found": found,
    }
