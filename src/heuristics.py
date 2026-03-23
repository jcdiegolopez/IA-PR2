"""Heuristic distance functions for informed search."""

from __future__ import annotations

import math

Coord = tuple[int, int]


def euclidean(a: Coord, b: Coord) -> float:
    """Return Euclidean distance between two grid coordinates."""
    return math.hypot(a[0] - b[0], a[1] - b[1])


def manhattan(a: Coord, b: Coord) -> float:
    """Return Manhattan distance between two grid coordinates."""
    return float(abs(a[0] - b[0]) + abs(a[1] - b[1]))
