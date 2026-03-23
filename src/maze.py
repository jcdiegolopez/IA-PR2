"""Maze loading, validation, and neighbor expansion utilities."""

from __future__ import annotations

from pathlib import Path

Grid = list[list[int]]
Coord = tuple[int, int]

FREE_CELL = 0
WALL_CELL = 1
START_CELL = 2
GOAL_CELL = 3
VALID_TOKENS = {FREE_CELL, WALL_CELL, START_CELL, GOAL_CELL}

# Correctness-critical neighbor order: Up, Right, Down, Left
NEIGHBOR_DELTAS: tuple[Coord, ...] = ((-1, 0), (0, 1), (1, 0), (0, -1))


def parse_maze_text(raw_text: str) -> tuple[Grid, Coord, Coord]:
    """Parse and validate maze text into grid/start/goal.

    Args:
        raw_text: Full maze file text.

    Returns:
        Tuple of (grid, start, goal).

    Raises:
        ValueError: If maze shape or cell encoding is invalid.
    """
    stripped = raw_text.strip()
    if not stripped:
        raise ValueError("Maze file is empty.")

    lines = [line.strip() for line in stripped.splitlines()]
    row_count = len(lines)
    col_count = len(lines[0])
    if row_count == 0 or col_count == 0:
        raise ValueError("Maze must have at least one row and one column.")

    grid: Grid = []
    start: Coord | None = None
    goal: Coord | None = None

    for row_idx, line in enumerate(lines):
        if len(line) != col_count:
            raise ValueError(
                "Inconsistent row width. "
                f"Expected {col_count}, got {len(line)} at row {row_idx}.",
            )

        row: list[int] = []
        for col_idx, char in enumerate(line):
            if not char.isdigit():
                raise ValueError(
                    f"Invalid token '{char}' at ({row_idx}, {col_idx}). "
                    "Only digits 0-3 are allowed.",
                )

            value = int(char)
            if value not in VALID_TOKENS:
                raise ValueError(
                    f"Invalid cell value {value} at ({row_idx}, {col_idx}).",
                )

            if value == START_CELL:
                if start is not None:
                    raise ValueError("Maze must contain exactly one start cell '2'.")
                start = (row_idx, col_idx)
            elif value == GOAL_CELL:
                if goal is not None:
                    raise ValueError("Maze must contain exactly one goal cell '3'.")
                goal = (row_idx, col_idx)

            row.append(value)

        grid.append(row)

    if start is None:
        raise ValueError("Maze does not contain a start cell '2'.")
    if goal is None:
        raise ValueError("Maze does not contain a goal cell '3'.")

    return grid, start, goal


def load_maze(file_path: str) -> tuple[Grid, Coord, Coord]:
    """Load maze file from disk and return validated structures.

    Args:
        file_path: Path to maze text file.

    Returns:
        Tuple of (grid, start, goal).

    Raises:
        FileNotFoundError: If file_path does not exist.
        ValueError: If maze content is malformed.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Maze file not found: {file_path}")

    return parse_maze_text(path.read_text(encoding="utf-8"))


def in_bounds(grid: Grid, coord: Coord) -> bool:
    """Return whether coord is inside the maze bounds."""
    row, col = coord
    return 0 <= row < len(grid) and 0 <= col < len(grid[0])


def is_walkable(grid: Grid, coord: Coord) -> bool:
    """Return whether coord is not a wall."""
    row, col = coord
    return grid[row][col] != WALL_CELL


def get_neighbors(grid: Grid, coord: Coord) -> list[Coord]:
    """Return walkable neighbors in required order: Up, Right, Down, Left."""
    row, col = coord
    neighbors: list[Coord] = []

    for d_row, d_col in NEIGHBOR_DELTAS:
        nxt = (row + d_row, col + d_col)
        if in_bounds(grid, nxt) and is_walkable(grid, nxt):
            neighbors.append(nxt)

    return neighbors
