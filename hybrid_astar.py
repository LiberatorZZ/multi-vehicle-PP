# hybrid_astar.py
"""
Hybrid A* path planner.

Public API
----------
    OccupancyMap           base class.  Sub-class OR replace with your own.
                            Must expose  .is_blocked(x, y) -> bool
                                         .x_min, .x_max, .y_min, .y_max   (world bounds)
                                         .resolution                       (grid cell size in metres)
    NumpyOccupancyMap      concrete implementation backed by a 2-D numpy array.
                            Construct with  NumpyOccupancyMap(grid, origin_xy, resolution).
                            Use  NumpyOccupancyMap.from_pgm(path)  to load a
                            standard ROS-style PGM occupancy grid from disk.
    hybrid_astar(start, goal, occ_map, dynamic_obs_xy, collision_radius)
                            returns List[(x, y, yaw)]  or  None if no path exists.

Design notes
------------
* State space: (grid_x, grid_y, heading_bin).
  heading_bin discretises [0, 2π) into N_HEADING bins (default 16).
* Transition set: for each heading bin we try moving straight and turning
  left / right by one bin.  Step length = resolution (one grid cell).
* Obstacle inflation: before search every cell within collision_radius of
  any point in dynamic_obs_xy is marked blocked.  Static occupancy from
  occ_map is checked cell-by-cell during expansion (no pre-inflation needed,
  but you CAN pre-inflate in your own OccupancyMap if you want).
* Cost: uniform step cost (grid distance).  Heuristic = Euclidean to goal.
* Post-processing: the discrete path is smoothed via linear interpolation
  at 0.5 * resolution spacing, and yaw is set to atan2(dy, dx) along the
  smoothed polyline (Dubins-style heading assignment).
* Thread-safety: stateless after construction  safe to call from multiple
  env workers if they each hold their own OccupancyMap instance.
"""

from __future__ import annotations

import heapq
import math
from typing import List, Optional, Tuple

import numpy as np


# ---------------------------------------------------------------------------
# Occupancy-map abstractions
# ---------------------------------------------------------------------------
class OccupancyMap:
    """
    Abstract base.  Replace / sub-class with YOUR occupancy map.

    The only contract the planner needs:
        .is_blocked(x: float, y: float) -> bool   # world coordinates
        .x_min, .x_max, .y_min, .y_max            # world-frame bounding box
        .resolution                                # metres per cell
    """

    def __init__(self):
        self.x_min: float = 0.0
        self.x_max: float = 100.0
        self.y_min: float = 0.0
        self.y_max: float = 100.0
        self.resolution: float = 1.0   # metres per grid cell

    def is_blocked(self, x: float, y: float) -> bool:
        """Return True if (x, y) is inside an occupied / out-of-bounds cell."""
        raise NotImplementedError("Sub-class OccupancyMap and implement is_blocked().")


class NumpyOccupancyMap(OccupancyMap):
    """
    Concrete OccupancyMap backed by a 2-D numpy bool array.

    Parameters
    ----------
    grid : np.ndarray, shape (rows, cols), dtype bool
        True  = blocked / occupied.
        Row 0 corresponds to y_max  (top of map).   ← standard image convention.
    origin_xy : (float, float)
        World (x, y) of the BOTTOM-LEFT corner of the grid (row=-1, col=0).
    resolution : float
        Metres per cell.

    Example – load a ROS PGM file
    -----------------------------
        occ = NumpyOccupancyMap.from_pgm("map.pgm", resolution=0.05, origin=(0, 0))
    """

    def __init__(self, grid: np.ndarray, origin_xy: Tuple[float, float], resolution: float):
        super().__init__()
        self._grid = grid.astype(bool)           # (rows, cols)  True=blocked
        self._rows, self._cols = self._grid.shape
        self.resolution = float(resolution)
        self._origin_x, self._origin_y = float(origin_xy[0]), float(origin_xy[1])

        self.x_min = self._origin_x
        self.x_max = self._origin_x + self._cols * self.resolution
        self.y_min = self._origin_y
        self.y_max = self._origin_y + self._rows * self.resolution

    # ---- coordinate helpers ----
    def _world_to_grid(self, x: float, y: float) -> Tuple[int, int]:
        col = int((x - self._origin_x) / self.resolution)
        row = int((self.y_max - y)      / self.resolution)   # row 0 = top = y_max
        return row, col

    def is_blocked(self, x: float, y: float) -> bool:
        if x < self.x_min or x > self.x_max or y < self.y_min or y > self.y_max:
            return True                                       # out of bounds = blocked
        row, col = self._world_to_grid(x, y)
        row = max(0, min(row, self._rows - 1))
        col = max(0, min(col, self._cols - 1))
        return bool(self._grid[row, col])

    # ---- factory: PGM loader ----
    @classmethod
    def from_pgm(cls, pgm_path: str, resolution: float = 0.05,
                 origin: Tuple[float, float] = (0.0, 0.0),
                 occupied_threshold: int = 205) -> "NumpyOccupancyMap":
        """
        Load a ROS-style PGM (P5 binary or P2 ASCII).
        Pixels with value < occupied_threshold  →  blocked.
        """
        from PIL import Image                                # pip install Pillow
        img = Image.open(pgm_path).convert("L")
        arr = np.array(img, dtype=np.uint8)                  # (rows, cols)
        grid = arr < occupied_threshold                      # True = blocked
        return cls(grid, origin_xy=origin, resolution=resolution)


# ---------------------------------------------------------------------------
# Hybrid A* core
# ---------------------------------------------------------------------------
N_HEADING = 16                          # number of discrete heading bins
TWO_PI    = 2.0 * math.pi


def _yaw_to_bin(yaw: float) -> int:
    """Map yaw ∈ [0, 2π) → bin index ∈ [0, N_HEADING)."""
    return int((yaw % TWO_PI) / TWO_PI * N_HEADING) % N_HEADING


def _bin_to_yaw(b: int) -> float:
    """Bin centre yaw in [0, 2π)."""
    return (b + 0.5) * TWO_PI / N_HEADING


def _inflate_dynamic(occ_map: OccupancyMap,
                     dynamic_obs_xy: np.ndarray,
                     collision_radius: float) -> set:
    """
    Return a set of (row, col) grid cells that are within collision_radius
    of any dynamic obstacle centre.  These are checked IN ADDITION to
    occ_map.is_blocked() during search.
    """
    if dynamic_obs_xy is None or len(dynamic_obs_xy) == 0:
        return set()

    res  = occ_map.resolution
    pad  = int(math.ceil(collision_radius / res)) + 1       # cells to check around each obs

    blocked: set = set()
    for obs in dynamic_obs_xy:
        cx, cy = float(obs[0]), float(obs[1])
        # world-frame bounding box of the inflation disc
        for di in range(-pad, pad + 1):
            for dj in range(-pad, pad + 1):
                wx = cx + di * res
                wy = cy + dj * res
                if math.hypot(wx - cx, wy - cy) > collision_radius:
                    continue
                # convert to grid indices relative to occ_map origin
                col = int((wx - occ_map.x_min) / res)
                row = int((occ_map.y_max - wy) / res)
                blocked.add((row, col))
    return blocked


def _world_to_grid_idx(x: float, y: float, occ_map: OccupancyMap) -> Tuple[int, int]:
    res = occ_map.resolution
    col = int((x - occ_map.x_min) / res)
    row = int((occ_map.y_max - y) / res)
    return row, col


def _grid_idx_to_world(row: int, col: int, occ_map: OccupancyMap) -> Tuple[float, float]:
    res = occ_map.resolution
    x = occ_map.x_min + (col + 0.5) * res
    y = occ_map.y_max - (row + 0.5) * res
    return x, y


def _is_cell_blocked(row: int, col: int,
                     occ_map: OccupancyMap,
                     inflated_set: set) -> bool:
    """Combined static + dynamic obstacle check for one grid cell."""
    if (row, col) in inflated_set:
        return True
    x, y = _grid_idx_to_world(row, col, occ_map)
    return occ_map.is_blocked(x, y)


# -- transition primitives --
# Each move: (d_row, d_col, d_heading_bin)
# We generate them once at import time.
def _build_motions() -> List[Tuple[int, int, int]]:
    """
    3 motions per heading bin: straight, turn-left-and-step, turn-right-and-step.
    d_heading_bin is the CHANGE applied BEFORE stepping.
    """
    motions = []
    for h in range(N_HEADING):
        yaw = _bin_to_yaw(h)
        # direction vector for this heading
        dx = math.cos(yaw)
        dy = math.sin(yaw)
        # grid deltas (note: row increases downward, so dy → -d_row)
        # We snap to the nearest integer cell displacement.
        d_col =  round(dx)
        d_row = -round(dy)                  # row 0 = top = +y
        if d_col == 0 and d_row == 0:
            d_col = 1                       # degenerate: force at least 1 cell move
        motions.append((d_row, d_col))
    return motions

_MOTIONS = _build_motions()                 # indexed by heading bin


def hybrid_astar(
    start: Tuple[float, float, float],          # (x, y, yaw_rad)
    goal:  Tuple[float, float, float],          # (x, y, yaw_rad)  – yaw ignored for goal test
    occ_map: Optional[OccupancyMap],            # None → treat entire plane as free
    dynamic_obs_xy: Optional[np.ndarray],       # (N, 2) – vehicles + static obstacles merged
    collision_radius: float = 4.0,              # metres
    max_expansions: int = 200_000,              # safety cap
) -> Optional[List[Tuple[float, float, float]]]:
    """
    Run Hybrid A* from *start* to *goal*.

    Returns
    -------
    List[(x, y, yaw_rad)]   – waypoint path (smoothed), or
    None                     – if no path found / occ_map is None and no fallback.
    """
    # --- trivial: no map at all → cannot plan ---
    if occ_map is None:
        print("[hybrid_astar] WARNING: OccupancyMap is None.  "
              "Returning straight-line path as fallback.")
        return _straight_line_fallback(start, goal)

    res = occ_map.resolution

    # --- start / goal grid cells ---
    s_row, s_col = _world_to_grid_idx(start[0], start[1], occ_map)
    g_row, g_col = _world_to_grid_idx(goal[0],  goal[1],  occ_map)
    s_hbin       = _yaw_to_bin(start[2] % TWO_PI)

    # --- inflate dynamic obstacles once ---
    inflated = _inflate_dynamic(occ_map, dynamic_obs_xy, collision_radius)

    # --- sanity: start / goal must not be blocked ---
    if _is_cell_blocked(s_row, s_col, occ_map, inflated):
        print("[hybrid_astar] WARNING: start cell is blocked.  No path.")
        return None
    if _is_cell_blocked(g_row, g_col, occ_map, inflated):
        print("[hybrid_astar] WARNING: goal cell is blocked.  No path.")
        return None

    # --- A* state: (row, col, heading_bin) ---
    start_state = (s_row, s_col, s_hbin)

    # g-cost map
    g_cost: dict = {start_state: 0.0}
    # parent map for path reconstruction
    parent: dict = {start_state: None}

    # priority queue: (f_cost, unique_tie_breaker, state)
    counter = 0
    heur_start = math.hypot(goal[0] - start[0], goal[1] - start[1])
    open_set: list = [(heur_start, counter, start_state)]
    counter += 1

    closed_set: set = set()

    # goal-reach tolerance in grid cells
    goal_tol = max(1, int(collision_radius / res))

    expansions = 0

    while open_set:
        if expansions >= max_expansions:
            print(f"[hybrid_astar] WARNING: hit max_expansions ({max_expansions}).")
            break

        f, _, state = heapq.heappop(open_set)
        if state in closed_set:
            continue
        closed_set.add(state)
        expansions += 1

        row, col, hbin = state

        # --- goal test (position only, ignore heading at goal) ---
        if abs(row - g_row) <= goal_tol and abs(col - g_col) <= goal_tol:
            # reconstruct
            return _reconstruct(state, parent, occ_map, goal)

        # --- expand neighbours: straight, turn-left, turn-right ---
        for dh in (-1, 0, 1):                       # heading change
            new_hbin = (hbin + dh) % N_HEADING
            d_row, d_col = _MOTIONS[new_hbin]
            new_row = row + d_row
            new_col = col + d_col

            new_state = (new_row, new_col, new_hbin)
            if new_state in closed_set:
                continue

            # bounds check
            if new_row < 0 or new_col < 0:
                continue
            # let is_blocked handle upper bounds via world-coord check

            if _is_cell_blocked(new_row, new_col, occ_map, inflated):
                continue

            # step cost: 1.0 for straight, 1.05 for turning (slight preference for straight)
            step_cost = 1.0 if dh == 0 else 1.05
            tentative_g = g_cost[state] + step_cost

            if new_state in g_cost and tentative_g >= g_cost[new_state]:
                continue

            g_cost[new_state]  = tentative_g
            parent[new_state]  = state

            # heuristic: world-frame Euclidean to goal
            wx, wy = _grid_idx_to_world(new_row, new_col, occ_map)
            h = math.hypot(goal[0] - wx, goal[1] - wy) / res   # normalise to grid units
            heapq.heappush(open_set, (tentative_g + h, counter, new_state))
            counter += 1

    # --- no path found ---
    print("[hybrid_astar] No path found after search.")
    return None


# ---------------------------------------------------------------------------
# Path reconstruction & post-processing
# ---------------------------------------------------------------------------
def _reconstruct(goal_state, parent: dict, occ_map: OccupancyMap,
                 goal_world: Tuple[float, float, float]) -> List[Tuple[float, float, float]]:
    """Walk parent pointers back, convert to world coords, smooth, assign yaw."""
    # --- grid path ---
    grid_path: list = []
    st = goal_state
    while st is not None:
        grid_path.append(st)
        st = parent[st]
    grid_path.reverse()

    # --- to world coords (cell centres) ---
    world_path: List[Tuple[float, float]] = []
    for row, col, _ in grid_path:
        world_path.append(_grid_idx_to_world(row, col, occ_map))

    # --- append exact goal position ---
    world_path.append((goal_world[0], goal_world[1]))

    # --- smooth: interpolate between consecutive points at 0.5*resolution spacing ---
    res = occ_map.resolution
    spacing = 0.5 * res
    smooth: List[Tuple[float, float]] = [world_path[0]]
    for i in range(1, len(world_path)):
        px, py = world_path[i - 1]
        qx, qy = world_path[i]
        seg_len = math.hypot(qx - px, qy - py)
        if seg_len < 1e-9:
            continue
        n_interp = max(1, int(math.ceil(seg_len / spacing)))
        for k in range(1, n_interp + 1):
            t = k / n_interp
            smooth.append((px + t * (qx - px), py + t * (qy - py)))

    # --- assign yaw = atan2(dy, dx) along polyline ---
    result: List[Tuple[float, float, float]] = []
    for i in range(len(smooth)):
        if i < len(smooth) - 1:
            dx = smooth[i + 1][0] - smooth[i][0]
            dy = smooth[i + 1][1] - smooth[i][1]
            yaw = math.atan2(dy, dx)
        else:
            # last point: keep previous yaw or use goal yaw
            yaw = goal_world[2] if len(result) == 0 else result[-1][2]
        result.append((smooth[i][0], smooth[i][1], yaw))

    return result if result else None


def _straight_line_fallback(start, goal, n_points: int = 40) -> List[Tuple[float, float, float]]:
    """Last-resort: straight line from start to goal with constant yaw."""
    sx, sy, _ = start
    gx, gy, _ = goal
    yaw = math.atan2(gy - sy, gx - sx)
    path = []
    for k in range(n_points + 1):
        t = k / n_points
        path.append((sx + t * (gx - sx), sy + t * (gy - sy), yaw))
    return path
