"""Metrics helpers for search results and reporting."""

from __future__ import annotations

import math
from statistics import mean, pstdev


def estimate_branching_factor(nodes_explored: int, path_length: int) -> float:
    """Estimate effective branching factor via binary search.

    Solves N = b + b^2 + ... + b^d where:
      - N is nodes_explored
      - d is path_length

    Returns 0.0 when the estimate is undefined/non-informative.
    """
    if nodes_explored <= 0 or path_length <= 0:
        return 0.0

    if path_length == 1:
        return float(nodes_explored)

    def geometric_sum(base: float, depth: int) -> float:
        total = 0.0
        power = base
        for _ in range(depth):
            total += power
            power *= base
        return total

    lo = 1e-9
    hi = max(2.0, float(nodes_explored))

    for _ in range(80):
        mid = (lo + hi) / 2.0
        value = geometric_sum(mid, path_length)
        if value < nodes_explored:
            lo = mid
        else:
            hi = mid

    estimate = (lo + hi) / 2.0
    if not math.isfinite(estimate):
        return 0.0
    return round(estimate, 6)


def summarize_numeric(values: list[float]) -> tuple[float, float]:
    """Return (mean, std) for values using population standard deviation."""
    if not values:
        return 0.0, 0.0
    if len(values) == 1:
        return float(values[0]), 0.0
    return float(mean(values)), float(pstdev(values))
