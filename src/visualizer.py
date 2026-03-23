"""Pygame visualizer for maze-solving animations."""

from __future__ import annotations

from collections import deque
from time import perf_counter

import pygame

from src.heuristics import euclidean, manhattan
from src.maze import get_neighbors, load_maze as load_maze_file

Grid = list[list[int]]
Coord = tuple[int, int]

WINDOW_WIDTH = 1400
WINDOW_HEIGHT = 800
LEFT_PANEL_WIDTH = int(WINDOW_WIDTH * 0.8)
RIGHT_PANEL_WIDTH = WINDOW_WIDTH - LEFT_PANEL_WIDTH

TOP_BAR_HEIGHT = 16
BOTTOM_BAR_HEIGHT = 16
GRID_PADDING = 10

FPS = 60
EXPLORE_RATE = 200.0
PATH_RATE = 50.0

COLOR_BG = (16, 18, 27)
COLOR_PANEL_BG = (28, 30, 44)
COLOR_BAR_BG = (36, 38, 55)
COLOR_TEXT = (230, 232, 238)
COLOR_TEXT_MUTED = (184, 188, 202)

COLOR_WALL = (26, 26, 46)  # #1a1a2e
COLOR_FREE = (232, 232, 232)  # #e8e8e8
COLOR_VISITED = (168, 216, 234)  # #a8d8ea
COLOR_PATH = (249, 202, 36)  # #f9ca24
COLOR_START = (106, 176, 76)  # #6ab04c
COLOR_GOAL = (229, 80, 57)  # #e55039
COLOR_CURRENT = (240, 147, 43)  # #f0932b

COLOR_BUTTON = (65, 70, 96)
COLOR_BUTTON_ACTIVE = (93, 101, 140)
COLOR_BUTTON_TEXT = (245, 246, 250)


class MazeVisualizer:
    """Interactive Pygame visualizer for maze-solving algorithms."""

    def __init__(self, grid: Grid, start: Coord, goal: Coord, maze_path: str | None = None):
        """Initialize visualizer state and UI resources."""
        self.grid = grid
        self.start = start
        self.goal = goal
        self.maze_path = maze_path

        self.current_algorithm_key = "bfs"
        self.current_heuristic_key = "manhattan"

        self.running = False
        self.step_mode = False
        self.step_requests = 0
        self.message = "Ready"

        self.visited_cells: set[Coord] = set()
        self.path_cells: list[Coord] = []
        self.current_cell: Coord | None = None

        self.nodes_explored_live = 0
        self.path_length_live = 0
        self.execution_time_live_ms = 0.0

        self.solve_started_at = 0.0
        self.solver_iter = None
        self.path_trace_iter = None
        self.last_result: dict | None = None

        self._explore_accumulator = 0.0
        self._path_accumulator = 0.0

        self.screen: pygame.Surface | None = None
        self.clock: pygame.time.Clock | None = None
        self.font_small: pygame.font.Font | None = None
        self.font_medium: pygame.font.Font | None = None

        self._base_grid_surface: pygame.Surface | None = None

        self.cell_size = 6
        self.grid_pixel_width = 0
        self.grid_pixel_height = 0
        self.grid_origin_x = 0
        self.grid_origin_y = 0

        self.algorithm_buttons: list[dict] = []
        self.heuristic_buttons: list[dict] = []
        self.load_button: dict = {}
        self.step_button: dict = {}
        self.toggle_walls_button: dict = {}

        self.walls_inverted = False

        self._recompute_grid_layout()

    def load_maze(self, path: str) -> None:
        """Load a new maze without restarting the process."""
        grid, start, goal = load_maze_file(path)
        self.grid = grid
        self.start = start
        self.goal = goal
        self.maze_path = path
        self.walls_inverted = False
        self._recompute_grid_layout()
        self._render_base_grid_surface()
        self._reset_animation_state()
        self.message = f"Laberinto cargado: {path}"
        self._start_solver()

    def _toggle_walls(self) -> None:
        """Toggle walls and free spaces (invert 0s and 1s in grid)."""
        for row_idx, row in enumerate(self.grid):
            for col_idx, value in enumerate(row):
                # Only toggle if it's a wall (1) or free space (0)
                # Keep start (2) and goal (3) unchanged
                if value == 0:
                    self.grid[row_idx][col_idx] = 1
                elif value == 1:
                    self.grid[row_idx][col_idx] = 0

        self.walls_inverted = not self.walls_inverted
        self._render_base_grid_surface()
        self._reset_animation_state()
        state = "activado" if self.walls_inverted else "desactivado"
        self.message = f"Toggle de muros {state}"
        self._start_solver()

    def _recompute_grid_layout(self) -> None:
        """Calculate dynamic cell size/layout so smaller mazes look larger."""
        rows = max(1, len(self.grid))
        cols = max(1, len(self.grid[0]))

        available_width = LEFT_PANEL_WIDTH - (GRID_PADDING * 2)
        available_height = WINDOW_HEIGHT - TOP_BAR_HEIGHT - BOTTOM_BAR_HEIGHT - (GRID_PADDING * 2)

        self.cell_size = max(1, min(available_width // cols, available_height // rows))
        self.grid_pixel_width = cols * self.cell_size
        self.grid_pixel_height = rows * self.cell_size

        self.grid_origin_x = (LEFT_PANEL_WIDTH - self.grid_pixel_width) // 2
        usable_top = TOP_BAR_HEIGHT + GRID_PADDING
        usable_height = WINDOW_HEIGHT - TOP_BAR_HEIGHT - BOTTOM_BAR_HEIGHT - (GRID_PADDING * 2)
        self.grid_origin_y = usable_top + (usable_height - self.grid_pixel_height) // 2

    def run(self, algorithm_fn, heuristic_fn=None) -> None:
        """Run interactive window and animate the given solver."""
        pygame.init()
        pygame.display.set_caption("Maze Solver Visualizer")

        self.screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))
        self.clock = pygame.time.Clock()
        self.font_small = pygame.font.SysFont("consolas", 14)
        self.font_medium = pygame.font.SysFont("consolas", 18)

        self.current_algorithm_key = self._algorithm_key_from_fn(algorithm_fn)
        if heuristic_fn is not None:
            self.current_heuristic_key = self._heuristic_key_from_fn(heuristic_fn)

        self._build_buttons()
        self._render_base_grid_surface()
        self._start_solver()

        self.running = True
        assert self.clock is not None
        while self.running:
            delta_seconds = self.clock.tick(FPS) / 1000.0
            self._handle_events()
            self._advance_animation(delta_seconds)
            self._draw_frame()

        pygame.quit()

    def _reset_animation_state(self) -> None:
        """Reset visual animation buffers and live metrics."""
        self.visited_cells.clear()
        self.path_cells.clear()
        self.current_cell = None
        self.nodes_explored_live = 0
        self.path_length_live = 0
        self.execution_time_live_ms = 0.0
        self.solve_started_at = perf_counter()
        self.solver_iter = None
        self.path_trace_iter = None
        self.last_result = None
        self._explore_accumulator = 0.0
        self._path_accumulator = 0.0
        self.step_requests = 0

    def _start_solver(self) -> None:
        """Create a new solver generator and start animation flow."""
        self._reset_animation_state()
        self.message = "Resolviendo..."

        heuristic_fn = (
            None
            if self.current_algorithm_key in {"bfs", "dfs"}
            else self._heuristic_fn_from_key(self.current_heuristic_key)
        )
        self.solver_iter = self._make_solver_generator(self.current_algorithm_key, heuristic_fn)

    def _algorithm_key_from_fn(self, algorithm_fn) -> str:
        """Infer algorithm key from function identity or name."""
        name = getattr(algorithm_fn, "__name__", "").lower()
        module = getattr(algorithm_fn, "__module__", "").lower()
        combined = f"{module}.{name}"
        for key in ("bfs", "dfs", "greedy", "astar"):
            if key in combined:
                return key
        return "bfs"

    def _heuristic_key_from_fn(self, heuristic_fn) -> str:
        """Infer heuristic key from function name."""
        name = getattr(heuristic_fn, "__name__", "").lower()
        if "euclid" in name:
            return "euclidean"
        return "manhattan"

    def _heuristic_fn_from_key(self, key: str):
        """Return heuristic callable by key."""
        return euclidean if key == "euclidean" else manhattan

    def _make_solver_generator(self, algorithm_key: str, heuristic_fn):
        """Dispatch to the selected algorithm generator."""
        if algorithm_key == "bfs":
            return self._bfs_generator()
        if algorithm_key == "dfs":
            return self._dfs_generator()
        if algorithm_key == "greedy":
            return self._greedy_generator(heuristic_fn or manhattan)
        if algorithm_key == "astar":
            return self._astar_generator(heuristic_fn or manhattan)
        return self._bfs_generator()

    def _reconstruct_path(self, parents: dict[Coord, Coord | None], goal: Coord) -> list[Coord]:
        """Reconstruct path from parent map."""
        path: list[Coord] = []
        cursor: Coord | None = goal
        while cursor is not None:
            path.append(cursor)
            cursor = parents[cursor]
        path.reverse()
        return path

    def _bfs_generator(self):
        """Yield node pops for BFS and return final metrics dict."""
        t0 = perf_counter()
        frontier: deque[Coord] = deque([self.start])
        visited: set[Coord] = {self.start}
        parents: dict[Coord, Coord | None] = {self.start: None}
        nodes_explored = 0

        found = False
        while frontier:
            current = frontier.popleft()
            nodes_explored += 1
            yield {"current": current, "nodes_explored": nodes_explored}

            if current == self.goal:
                found = True
                break

            for neighbor in get_neighbors(self.grid, current):
                if neighbor in visited:
                    continue
                visited.add(neighbor)
                parents[neighbor] = current
                frontier.append(neighbor)

        path = self._reconstruct_path(parents, self.goal) if found else []
        return {
            "algorithm": "BFS",
            "heuristic": None,
            "path": path,
            "path_length": max(0, len(path) - 1),
            "nodes_explored": nodes_explored,
            "execution_time_ms": (perf_counter() - t0) * 1000.0,
            "branching_factor": 0.0,
            "solution_found": found,
        }

    def _dfs_generator(self):
        """Yield node pops for DFS and return final metrics dict."""
        t0 = perf_counter()
        frontier: list[Coord] = [self.start]
        visited: set[Coord] = {self.start}
        parents: dict[Coord, Coord | None] = {self.start: None}
        nodes_explored = 0

        found = False
        while frontier:
            current = frontier.pop()
            nodes_explored += 1
            yield {"current": current, "nodes_explored": nodes_explored}

            if current == self.goal:
                found = True
                break

            for neighbor in reversed(get_neighbors(self.grid, current)):
                if neighbor in visited:
                    continue
                visited.add(neighbor)
                parents[neighbor] = current
                frontier.append(neighbor)

        path = self._reconstruct_path(parents, self.goal) if found else []
        return {
            "algorithm": "DFS",
            "heuristic": None,
            "path": path,
            "path_length": max(0, len(path) - 1),
            "nodes_explored": nodes_explored,
            "execution_time_ms": (perf_counter() - t0) * 1000.0,
            "branching_factor": 0.0,
            "solution_found": found,
        }

    def _greedy_generator(self, heuristic_fn):
        """Yield node pops for Greedy search and return final metrics dict."""
        import heapq

        t0 = perf_counter()
        heap: list[tuple[float, int, Coord]] = []
        tie_breaker = 0
        heapq.heappush(heap, (heuristic_fn(self.start, self.goal), tie_breaker, self.start))

        visited: set[Coord] = {self.start}
        parents: dict[Coord, Coord | None] = {self.start: None}
        nodes_explored = 0

        found = False
        while heap:
            _, _, current = heapq.heappop(heap)
            nodes_explored += 1
            yield {"current": current, "nodes_explored": nodes_explored}

            if current == self.goal:
                found = True
                break

            for neighbor in get_neighbors(self.grid, current):
                if neighbor in visited:
                    continue
                visited.add(neighbor)
                parents[neighbor] = current
                tie_breaker += 1
                heapq.heappush(
                    heap,
                    (heuristic_fn(neighbor, self.goal), tie_breaker, neighbor),
                )

        path = self._reconstruct_path(parents, self.goal) if found else []
        return {
            "algorithm": "Greedy",
            "heuristic": getattr(heuristic_fn, "__name__", None),
            "path": path,
            "path_length": max(0, len(path) - 1),
            "nodes_explored": nodes_explored,
            "execution_time_ms": (perf_counter() - t0) * 1000.0,
            "branching_factor": 0.0,
            "solution_found": found,
        }

    def _astar_generator(self, heuristic_fn):
        """Yield node pops for A* and return final metrics dict."""
        import heapq

        t0 = perf_counter()
        heap: list[tuple[float, int, Coord]] = []
        tie_breaker = 0
        g_score: dict[Coord, float] = {self.start: 0.0}
        heapq.heappush(heap, (heuristic_fn(self.start, self.goal), tie_breaker, self.start))

        closed: set[Coord] = set()
        parents: dict[Coord, Coord | None] = {self.start: None}
        nodes_explored = 0

        found = False
        while heap:
            _, _, current = heapq.heappop(heap)
            if current in closed:
                continue

            closed.add(current)
            nodes_explored += 1
            yield {"current": current, "nodes_explored": nodes_explored}

            if current == self.goal:
                found = True
                break

            current_g = g_score[current]
            for neighbor in get_neighbors(self.grid, current):
                tentative_g = current_g + 1.0
                if neighbor in closed and tentative_g >= g_score.get(neighbor, float("inf")):
                    continue
                if tentative_g < g_score.get(neighbor, float("inf")):
                    parents[neighbor] = current
                    g_score[neighbor] = tentative_g
                    tie_breaker += 1
                    f_score = tentative_g + heuristic_fn(neighbor, self.goal)
                    heapq.heappush(heap, (f_score, tie_breaker, neighbor))

        path = self._reconstruct_path(parents, self.goal) if found else []
        return {
            "algorithm": "A*",
            "heuristic": getattr(heuristic_fn, "__name__", None),
            "path": path,
            "path_length": max(0, len(path) - 1),
            "nodes_explored": nodes_explored,
            "execution_time_ms": (perf_counter() - t0) * 1000.0,
            "branching_factor": 0.0,
            "solution_found": found,
        }

    def _path_trace_generator(self, path: list[Coord]):
        """Yield path coordinates one by one for path animation."""
        for node in path:
            yield node

    def _advance_animation(self, delta_seconds: float) -> None:
        """Progress solver and path animations based on timing mode."""
        if self.solver_iter is not None and self.path_trace_iter is None:
            self.execution_time_live_ms = (perf_counter() - self.solve_started_at) * 1000.0
            self._advance_solver(delta_seconds)
            return

        if self.path_trace_iter is not None:
            self._advance_path_trace(delta_seconds)

    def _advance_solver(self, delta_seconds: float) -> None:
        """Advance solver iterator with either real-time or step mode pacing."""
        if self.step_mode:
            steps = self.step_requests
            self.step_requests = 0
        else:
            self._explore_accumulator += delta_seconds * EXPLORE_RATE
            steps = int(self._explore_accumulator)
            self._explore_accumulator -= steps

        for _ in range(max(0, steps)):
            if self.solver_iter is None:
                break
            try:
                event = next(self.solver_iter)
                current = event["current"]
                self.current_cell = current
                self.visited_cells.add(current)
                self.nodes_explored_live = int(event["nodes_explored"])
            except StopIteration as stop:
                result = stop.value or {}
                self.last_result = result
                self.execution_time_live_ms = float(result.get("execution_time_ms", 0.0))
                path = result.get("path", [])
                self.path_length_live = int(result.get("path_length", 0))
                self.path_trace_iter = self._path_trace_generator(path)
                self.solver_iter = None
                self.message = "Resuelto" if result.get("solution_found") else "Sin solucion"
                break

    def _advance_path_trace(self, delta_seconds: float) -> None:
        """Advance final path trace animation."""
        if self.step_mode:
            steps = self.step_requests
            self.step_requests = 0
        else:
            self._path_accumulator += delta_seconds * PATH_RATE
            steps = int(self._path_accumulator)
            self._path_accumulator -= steps

        for _ in range(max(0, steps)):
            if self.path_trace_iter is None:
                break
            try:
                node = next(self.path_trace_iter)
                self.path_cells.append(node)
                self.current_cell = node
            except StopIteration:
                self.path_trace_iter = None
                self.current_cell = None
                break

    def _handle_events(self) -> None:
        """Process window events and UI interactions."""
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.running = False
                return

            if event.type == pygame.KEYDOWN and event.key == pygame.K_SPACE and self.step_mode:
                self.step_requests += 1

            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                self._handle_click(event.pos)

    def _handle_click(self, mouse_pos: tuple[int, int]) -> None:
        """Handle button click actions."""
        for btn in self.algorithm_buttons:
            if btn["rect"].collidepoint(mouse_pos):
                self.current_algorithm_key = btn["value"]
                self._start_solver()
                return

        for btn in self.heuristic_buttons:
            if btn["rect"].collidepoint(mouse_pos):
                self.current_heuristic_key = btn["value"]
                self._start_solver()
                return

        if self.load_button and self.load_button["rect"].collidepoint(mouse_pos):
            self._open_file_dialog_and_load()
            return

        if self.step_button and self.step_button["rect"].collidepoint(mouse_pos):
            self.step_mode = not self.step_mode
            self.step_requests = 0
            state = "ACTIVO" if self.step_mode else "INACTIVO"
            self.message = f"Modo paso a paso {state}"
            return

        if self.toggle_walls_button and self.toggle_walls_button["rect"].collidepoint(mouse_pos):
            self._toggle_walls()
            return

    def _open_file_dialog_and_load(self) -> None:
        """Open file dialog and load selected maze path."""
        try:
            import tkinter as tk
            from tkinter import filedialog

            root = tk.Tk()
            root.withdraw()
            selected = filedialog.askopenfilename(
                title="Selecciona archivo de laberinto",
                filetypes=[("Archivos de texto", "*.txt"), ("Todos los archivos", "*.*")],
            )
            root.destroy()

            if selected:
                self.load_maze(selected)
        except Exception as exc:  # pragma: no cover - GUI-specific fallback path
            self.message = f"No se pudo cargar: {exc}"

    def _build_buttons(self) -> None:
        """Build static button rectangles for top and bottom bars."""
        top_y = 2
        h = TOP_BAR_HEIGHT - 4

        x = 8
        self.algorithm_buttons = []
        for label, value, width in (
            ("BFS", "bfs", 56),
            ("DFS", "dfs", 56),
            ("Greedy", "greedy", 86),
            ("A*", "astar", 56),
        ):
            self.algorithm_buttons.append(
                {
                    "label": label,
                    "value": value,
                    "rect": pygame.Rect(x, top_y, width, h),
                },
            )
            x += width + 8

        x += 14
        self.heuristic_buttons = []
        for label, value, width in (
            ("Euclidean", "euclidean", 100),
            ("Manhattan", "manhattan", 106),
        ):
            self.heuristic_buttons.append(
                {
                    "label": label,
                    "value": value,
                    "rect": pygame.Rect(x, top_y, width, h),
                },
            )
            x += width + 8

        bottom_y = WINDOW_HEIGHT - BOTTOM_BAR_HEIGHT + 2
        self.load_button = {
            "label": "Cargar",
            "rect": pygame.Rect(8, bottom_y, 100, BOTTOM_BAR_HEIGHT - 4),
        }
        self.step_button = {
            "label": "Paso: OFF",
            "rect": pygame.Rect(120, bottom_y, 100, BOTTOM_BAR_HEIGHT - 4),
        }
        self.toggle_walls_button = {
            "label": "Toggle Muros",
            "rect": pygame.Rect(232, bottom_y, 130, BOTTOM_BAR_HEIGHT - 4),
        }

    def _render_base_grid_surface(self) -> None:
        """Render static maze cells once to an off-screen surface."""
        surface = pygame.Surface((self.grid_pixel_width, self.grid_pixel_height))
        for row_idx, row in enumerate(self.grid):
            for col_idx, value in enumerate(row):
                color = COLOR_FREE
                if value == 1:
                    color = COLOR_WALL
                elif value == 2:
                    color = COLOR_START
                elif value == 3:
                    color = COLOR_GOAL

                rect = pygame.Rect(
                    col_idx * self.cell_size,
                    row_idx * self.cell_size,
                    self.cell_size,
                    self.cell_size,
                )
                pygame.draw.rect(surface, color, rect)

        self._base_grid_surface = surface

    def _draw_frame(self) -> None:
        """Draw complete frame for current visualizer state."""
        assert self.screen is not None
        assert self.font_small is not None
        assert self.font_medium is not None
        assert self._base_grid_surface is not None

        self.screen.fill(COLOR_BG)

        pygame.draw.rect(self.screen, COLOR_BAR_BG, pygame.Rect(0, 0, WINDOW_WIDTH, TOP_BAR_HEIGHT))
        pygame.draw.rect(
            self.screen,
            COLOR_BAR_BG,
            pygame.Rect(0, WINDOW_HEIGHT - BOTTOM_BAR_HEIGHT, WINDOW_WIDTH, BOTTOM_BAR_HEIGHT),
        )

        self.screen.blit(self._base_grid_surface, (self.grid_origin_x, self.grid_origin_y))

        for row, col in self.visited_cells:
            rect = pygame.Rect(
                self.grid_origin_x + col * self.cell_size,
                self.grid_origin_y + row * self.cell_size,
                self.cell_size,
                self.cell_size,
            )
            pygame.draw.rect(self.screen, COLOR_VISITED, rect)

        for row, col in self.path_cells:
            rect = pygame.Rect(
                self.grid_origin_x + col * self.cell_size,
                self.grid_origin_y + row * self.cell_size,
                self.cell_size,
                self.cell_size,
            )
            pygame.draw.rect(self.screen, COLOR_PATH, rect)

        if self.current_cell is not None:
            row, col = self.current_cell
            rect = pygame.Rect(
                self.grid_origin_x + col * self.cell_size,
                self.grid_origin_y + row * self.cell_size,
                self.cell_size,
                self.cell_size,
            )
            pygame.draw.rect(self.screen, COLOR_CURRENT, rect)

        s_row, s_col = self.start
        g_row, g_col = self.goal
        pygame.draw.rect(
            self.screen,
            COLOR_START,
            pygame.Rect(
                self.grid_origin_x + s_col * self.cell_size,
                self.grid_origin_y + s_row * self.cell_size,
                self.cell_size,
                self.cell_size,
            ),
        )
        pygame.draw.rect(
            self.screen,
            COLOR_GOAL,
            pygame.Rect(
                self.grid_origin_x + g_col * self.cell_size,
                self.grid_origin_y + g_row * self.cell_size,
                self.cell_size,
                self.cell_size,
            ),
        )

        pygame.draw.rect(
            self.screen,
            COLOR_PANEL_BG,
            pygame.Rect(LEFT_PANEL_WIDTH, 0, RIGHT_PANEL_WIDTH, WINDOW_HEIGHT),
        )

        self._draw_buttons()
        self._draw_sidebar()

        pygame.display.flip()

    def _draw_buttons(self) -> None:
        """Draw top and bottom bar buttons."""
        assert self.screen is not None
        assert self.font_small is not None

        for btn in self.algorithm_buttons:
            active = btn["value"] == self.current_algorithm_key
            self._draw_button(btn["rect"], btn["label"], active)

        heuristic_active = self.current_algorithm_key in {"greedy", "astar"}
        for btn in self.heuristic_buttons:
            active = heuristic_active and btn["value"] == self.current_heuristic_key
            self._draw_button(btn["rect"], btn["label"], active)

        self.step_button["label"] = f"Paso: {'ON' if self.step_mode else 'OFF'}"
        self._draw_button(self.load_button["rect"], self.load_button["label"], False)
        self._draw_button(self.step_button["rect"], self.step_button["label"], self.step_mode)
        self._draw_button(self.toggle_walls_button["rect"], self.toggle_walls_button["label"], self.walls_inverted)

    def _draw_button(self, rect: pygame.Rect, label: str, active: bool) -> None:
        """Draw one rectangular button with centered label."""
        assert self.screen is not None
        assert self.font_small is not None

        fill = COLOR_BUTTON_ACTIVE if active else COLOR_BUTTON
        pygame.draw.rect(self.screen, fill, rect, border_radius=4)
        text = self.font_small.render(label, True, COLOR_BUTTON_TEXT)
        text_rect = text.get_rect(center=rect.center)
        self.screen.blit(text, text_rect)

    def _draw_sidebar(self) -> None:
        """Draw live metrics and status in right panel."""
        assert self.screen is not None
        assert self.font_small is not None
        assert self.font_medium is not None

        x0 = LEFT_PANEL_WIDTH + 14
        y = 26

        title = self.font_medium.render("Metricas", True, COLOR_TEXT)
        self.screen.blit(title, (x0, y))
        y += 34

        algo_label = {
            "bfs": "BFS",
            "dfs": "DFS",
            "greedy": "Greedy",
            "astar": "A*",
        }.get(self.current_algorithm_key, self.current_algorithm_key.upper())

        heuristic_label = (
            "Ninguna"
            if self.current_algorithm_key in {"bfs", "dfs"}
            else self.current_heuristic_key
        )

        lines = [
            f"Algoritmo: {algo_label}",
            f"Heuristica: {heuristic_label}",
            f"Nodos explorados: {self.nodes_explored_live}",
            f"Longitud del camino: {self.path_length_live}",
            f"Tiempo de ejecucion: {self.execution_time_live_ms:.2f} ms",
            f"Modo paso: {'ON' if self.step_mode else 'OFF'}",
            f"Toggle muros: {'ACTIVO' if self.walls_inverted else 'INACTIVO'}",
            f"Estado: {self.message}",
        ]

        for line in lines:
            text = self.font_small.render(line, True, COLOR_TEXT)
            self.screen.blit(text, (x0, y))
            y += 24

        y += 8
        help_lines = [
            "Controles:",
            "- Click arriba para reejecutar",
            "- Click en Cargar para abrir",
            "- Click en Toggle para invertir",
            "- Espacio avanza un paso",
            "  cuando Modo paso esta ON",
        ]
        for line in help_lines:
            text = self.font_small.render(line, True, COLOR_TEXT_MUTED)
            self.screen.blit(text, (x0, y))
            y += 22
