"""CLI entry point for the maze solver project."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.algorithms import astar, bfs, dfs, greedy
from src.heuristics import euclidean, manhattan
from src.maze import load_maze
from src.runner import run_base_case, run_random_simulation


def build_parser() -> argparse.ArgumentParser:
    """Create CLI parser."""
    parser = argparse.ArgumentParser(description="Maze Solver - AI Search Algorithms")
    parser.add_argument("--maze", required=True, help="Path to maze text file")
    parser.add_argument(
        "--algorithm",
        default="all",
        choices=["all", "bfs", "dfs", "greedy", "astar"],
        help="Algorithm selection",
    )
    parser.add_argument(
        "--heuristic",
        default="both",
        choices=["both", "euclidean", "manhattan"],
        help="Heuristic selection for Greedy and A*",
    )
    parser.add_argument(
        "--mode",
        default="base",
        choices=["base", "random"],
        help="Execution mode",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=10,
        help="Number of random samples when --mode random",
    )
    parser.add_argument(
        "--gui",
        action="store_true",
        help="Launch Pygame visualizer instead of CLI table output",
    )
    return parser


def select_algorithm_function(algorithm: str):
    """Map CLI algorithm option to one algorithm solve function for GUI mode."""
    mapping = {
        "bfs": bfs.solve,
        "dfs": dfs.solve,
        "greedy": greedy.solve,
        "astar": astar.solve,
    }
    return mapping.get(algorithm, bfs.solve)


def select_heuristic_function(heuristic: str):
    """Map CLI heuristic option to one heuristic function for GUI mode."""
    if heuristic == "euclidean":
        return euclidean
    return manhattan


def format_table(results: list[dict]) -> str:
    """Format results as aligned table text."""
    headers = ["Algorithm", "Heuristic", "Path Len", "Nodes", "Time (ms)", "BF"]
    rows: list[list[str]] = []

    for item in results:
        rows.append(
            [
                str(item["algorithm"]),
                str(item["heuristic"]),
                str(item["path_length"]),
                str(item["nodes_explored"]),
                f"{item['execution_time_ms']:.3f}",
                f"{item['branching_factor']:.4f}",
            ],
        )

    widths = [len(h) for h in headers]
    for row in rows:
        for idx, cell in enumerate(row):
            widths[idx] = max(widths[idx], len(cell))

    def _render_row(columns: list[str]) -> str:
        return "  ".join(col.ljust(widths[i]) for i, col in enumerate(columns))

    lines = [_render_row(headers), _render_row(["-" * w for w in widths])]
    lines.extend(_render_row(row) for row in rows)
    return "\n".join(lines)


def save_results(payload: dict, output_file: str = "report/results.json") -> None:
    """Persist JSON results to report directory."""
    path = Path(output_file)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main() -> int:
    """Program entrypoint."""
    parser = build_parser()
    args = parser.parse_args()

    try:
        grid, start, goal = load_maze(args.maze)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}")
        return 1

    if args.gui:
        try:
            from src.visualizer import MazeVisualizer
        except Exception:
            print("Warning: Pygame visualizer unavailable, falling back to CLI mode.")
        else:
            algorithm_fn = select_algorithm_function(args.algorithm)
            heuristic_fn = select_heuristic_function(args.heuristic)
            visualizer = MazeVisualizer(grid=grid, start=start, goal=goal, maze_path=args.maze)
            visualizer.run(algorithm_fn=algorithm_fn, heuristic_fn=heuristic_fn)
            return 0

    try:
        base_results = run_base_case(
            grid=grid,
            start=start,
            goal=goal,
            algorithm=args.algorithm,
            heuristic=args.heuristic,
        )
    except ValueError as exc:
        print(f"Error: {exc}")
        return 1

    print("\nBase Case Results")
    print(format_table(base_results))

    payload: dict = {"base_case": base_results}

    if args.mode == "random":
        try:
            random_results = run_random_simulation(
                grid=grid,
                goal=goal,
                algorithm=args.algorithm,
                heuristic=args.heuristic,
                samples=args.samples,
            )
        except ValueError as exc:
            print(f"Error: {exc}")
            return 1

        payload["random_simulations"] = random_results
        print("\nRandom Simulation")
        print(f"Samples: {random_results['num_samples']}")

    save_results(payload)
    print("\nSaved report/results.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
