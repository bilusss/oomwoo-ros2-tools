# Copyright 2026 OOMWOO
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
Belief-based coverage core (pure numpy, no rclpy).

Stamps a cleaning disk along the robot's localized path and reports which
reachable free cells have been swept. It mirrors what the sim-only
coverage_meter derives from the map: ``free`` = known and below the occupancy
threshold, ``reachable`` = 4-connected flood fill of ``free`` from the first
pose, ratio = covered reachable cells / reachable cells. The difference is the
input: poses come from localization, not ground truth.

"Reachable" is the meter's serviceable set (``_ensure_reachable``): the flood
fill from the first pose, minus what the robot centre cannot approach
(``robot_radius``), grown by the cleaning disk, minus the ``edge_margin`` band
left to floor-care. Keep it identical to the meter or the coverage target
means something else.
"""

import math
from typing import Optional

import numpy as np

OCC_THRESH = 50
COVERED_CELL = 100


def free_mask(data, height: int, width: int) -> np.ndarray:
    """Return the free cells of an OccupancyGrid payload (known and < 50)."""
    grid = np.asarray(data, dtype=np.int16).reshape(height, width)
    return (grid >= 0) & (grid < OCC_THRESH)


def dilate(mask, radius):
    """Grow ``mask`` by ``radius`` steps of the 4-neighbour element."""
    out = mask.copy()
    for _ in range(radius):
        n = out.copy()
        n[1:, :] |= out[:-1, :]
        n[:-1, :] |= out[1:, :]
        n[:, 1:] |= out[:, :-1]
        n[:, :-1] |= out[:, 1:]
        out = n
    return out


def nearest_free(free, cx, cy, max_r=20):
    """Return (row, col) of a free cell at or near (cx, cy), else None."""
    h, w = free.shape
    if 0 <= cy < h and 0 <= cx < w and free[cy, cx]:
        return (cy, cx)
    for r in range(1, max_r):
        y0, y1 = max(0, cy - r), min(h, cy + r + 1)
        x0, x1 = max(0, cx - r), min(w, cx + r + 1)
        sub = free[y0:y1, x0:x1]
        if sub.any():
            ys, xs = np.where(sub)
            return (y0 + int(ys[0]), x0 + int(xs[0]))
    return None


def flood_fill(free, start):
    """4-connected flood fill of the free region containing ``start``."""
    h, w = free.shape
    out = np.zeros_like(free, dtype=bool)
    stack = [start]
    out[start] = True
    while stack:
        y, x = stack.pop()
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            ny, nx = y + dy, x + dx
            if 0 <= ny < h and 0 <= nx < w and free[ny, nx] and not out[ny, nx]:
                out[ny, nx] = True
                stack.append((ny, nx))
    return out


def stamp_disk(covered, mask, cx, cy, rad) -> int:
    """Mark the cleaning disk inside ``mask``; return newly covered cells."""
    h, w = covered.shape
    y0, y1 = max(0, cy - rad), min(h, cy + rad + 1)
    x0, x1 = max(0, cx - rad), min(w, cx + rad + 1)
    if y0 >= y1 or x0 >= x1:
        return 0
    ys = np.arange(y0, y1)[:, None]
    xs = np.arange(x0, x1)[None, :]
    disk = (ys - cy) ** 2 + (xs - cx) ** 2 <= rad * rad
    add = disk & mask[y0:y1, x0:x1] & ~covered[y0:y1, x0:x1]
    covered[y0:y1, x0:x1] |= add
    return int(add.sum())


class CoverageBelief:
    """Covered-cell belief built from a stream of localized poses."""

    def __init__(self, cleaning_radius: float = 0.16,
                 max_pose_step_m: float = 0.5, robot_radius: float = 0.175,
                 edge_margin: float = 0.15) -> None:
        self.cleaning_radius = float(cleaning_radius)
        self.robot_radius = float(robot_radius)
        self.edge_margin = float(edge_margin)
        self.max_pose_step = float(max_pose_step_m)
        self.jumps = 0
        self.resolution = 0.0
        self.origin = (0.0, 0.0)
        self.free: Optional[np.ndarray] = None
        self.covered: Optional[np.ndarray] = None
        self.reachable: Optional[np.ndarray] = None
        self.total_reachable = 0
        self.last_xy: Optional[tuple] = None

    @property
    def has_map(self) -> bool:
        return self.free is not None

    def set_map(self, data, width: int, height: int, resolution: float,
                origin_x: float, origin_y: float) -> None:
        """Set the map once; later calls are ignored, like the meter."""
        if self.has_map:
            return
        self.free = free_mask(data, height, width)
        self.covered = np.zeros_like(self.free, dtype=bool)
        self.resolution = float(resolution)
        self.origin = (float(origin_x), float(origin_y))

    def restart_path(self) -> None:
        """Forget the previous pose so the next pose does not sweep a segment."""
        self.last_xy = None

    def _cell(self, x: float, y: float) -> tuple:
        return (int((x - self.origin[0]) / self.resolution),
                int((y - self.origin[1]) / self.resolution))

    def _ensure_reachable(self, cx: int, cy: int) -> None:
        if self.reachable is not None:
            return
        start = nearest_free(self.free, cx, cy)
        if start is None:
            return
        reach = flood_fill(self.free, start)
        res = self.resolution
        r_robot = max(1, int(round(self.robot_radius / res)))
        r_clean = max(1, int(round(self.cleaning_radius / res)))
        drivable = reach & ~dilate(~self.free, r_robot)
        cleanable = dilate(drivable, r_clean) & reach
        em = max(0, int(round(self.edge_margin / res)))
        if em > 0:
            cleanable = cleanable & ~dilate(~self.free, em)
        self.reachable = cleanable
        self.total_reachable = int(cleanable.sum())

    def add_pose(self, x: float, y: float) -> bool:
        """
        Stamp the disk along the segment from the previous pose to this one.

        Returns True when the pose was stamped, False when it was ignored
        (no map yet, no free start cell) or treated as a jump. A step longer
        than ``max_pose_step_m`` is a relocalization: nothing is swept, the
        path restarts at the new pose and ``jumps`` is incremented.
        """
        if not self.has_map:
            return False
        cx, cy = self._cell(x, y)
        self._ensure_reachable(cx, cy)
        if self.reachable is None:
            return False
        rad = max(1, int(round(self.cleaning_radius / self.resolution)))
        prev = self.last_xy
        self.last_xy = (x, y)
        if prev is None:
            stamp_disk(self.covered, self.reachable, cx, cy, rad)
            return True
        dist = math.hypot(x - prev[0], y - prev[1])
        if dist > self.max_pose_step:
            self.jumps += 1
            return False
        n = max(1, int(math.ceil(dist / (0.5 * self.resolution))))
        for i in range(1, n + 1):
            f = i / n
            sx, sy = self._cell(prev[0] + f * (x - prev[0]),
                                prev[1] + f * (y - prev[1]))
            stamp_disk(self.covered, self.reachable, sx, sy, rad)
        return True

    def ratio(self) -> float:
        """Covered reachable cells over reachable cells (0.0 before a start)."""
        if self.total_reachable == 0 or self.covered is None:
            return 0.0
        return float((self.covered & self.reachable).sum()) / self.total_reachable

    def grid_data(self) -> list:
        """Return OccupancyGrid data: 100 = covered reachable cell, else 0."""
        data = np.zeros(self.covered.shape, dtype=np.int8)
        data[self.covered & self.reachable] = COVERED_CELL
        return data.reshape(-1).tolist()
