# Maze Solver - Proyecto de Busqueda (IA)

Este proyecto implementa algoritmos clasicos de busqueda para resolver laberintos en texto.

Algoritmos incluidos:
- BFS (Breadth-First Search)
- DFS (Depth-First Search)
- Greedy Best-First Search
- A*

Tambien incluye:
- Modo CLI (tabla de resultados en consola)
- Modo GUI con Pygame (animacion paso a paso)
- Exportacion de resultados a `report/results.json`

## Estructura del proyecto

```text
IA-PR2/
  main.py
  README.md
  requirements.txt
  AGENTS.md
  mazes/
    test_maze.txt
  src/
    maze.py
    heuristics.py
    metrics.py
    runner.py
    visualizer.py
    algorithms/
      bfs.py
      dfs.py
      greedy.py
      astar.py
```

## Formato del laberinto

El laberinto se lee desde un `.txt` con filas de digitos.

Valores de celdas:
- `0`: camino libre
- `1`: muro
- `2`: inicio
- `3`: meta

Nota: actualmente el cargador valida laberintos rectangulares (todas las filas con el mismo ancho), con un solo `2` y un solo `3`.

## Requisitos

- Python 3.10+
- Dependencias de `requirements.txt` (actualmente `pygame-ce` para GUI)

## Instalacion y entorno virtual

En Windows PowerShell:

```bash
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Como ejecutarlo

### 1) Modo CLI (recomendado para metricas)

Ejecuta todos los algoritmos:

```bash
python main.py --maze mazes/test_maze.txt --algorithm all --heuristic both
```

Opciones utiles:
- `--algorithm`: `all | bfs | dfs | greedy | astar`
- `--heuristic`: `both | euclidean | manhattan` (aplica a Greedy y A*)
- `--mode`: `base | random`
- `--samples`: cantidad de muestras para modo `random`

Ejemplo modo aleatorio:

```bash
python main.py --maze mazes/test_maze.txt --mode random --samples 10 --algorithm all --heuristic both
```

Salida:
- Tabla en consola (algoritmo, heuristica, nodos, longitud de camino, tiempo, BF)
- Archivo JSON en `report/results.json`

### 2) Modo GUI (visualizacion)

```bash
python main.py --maze mazes/test_maze.txt --gui
```

Si Pygame no esta disponible, el programa vuelve automaticamente al modo CLI.

## Uso de la GUI

En la ventana:
- Barra superior: botones de algoritmo (`BFS`, `DFS`, `Greedy`, `A*`) y heuristica
- Panel izquierdo: dibujo del laberinto y animacion
- Panel derecho: metricas en vivo
- Barra inferior:
  - `Cargar`: abre selector de archivo para cargar otro laberinto sin reiniciar
  - `Paso: ON/OFF`: activa modo paso a paso

Controles:
- Click en botones para reejecutar
- Con `Paso: ON`, presiona `Espacio` para avanzar un nodo por vez

## Como interpretar colores en GUI

- Muro: `#1a1a2e`
- Libre: `#e8e8e8`
- Visitado: `#a8d8ea`
- Camino final: `#f9ca24`
- Inicio: `#6ab04c`
- Meta: `#e55039`
- Nodo actual: `#f0932b`

## Solucion de problemas rapida

- Error de archivo no encontrado: verifica ruta en `--maze`
- Error de formato: revisa que todas las filas tengan mismo ancho y que exista un solo `2` y un solo `3`
- GUI no abre: confirma que el entorno virtual este activo e instala dependencias con `pip install -r requirements.txt`

## Comandos de referencia

```bash
# Ejecutar base
python main.py --maze mazes/test_maze.txt --algorithm all --heuristic both

# Ejecutar GUI
python main.py --maze mazes/test_maze.txt --gui

# Ejecutar random
python main.py --maze mazes/test_maze.txt --mode random --samples 10
```
