#!/usr/bin/env python3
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
Look for the dock without knowing where the robot is (no ROS in here).

A dock stands against a wall and faces away from it, and its beacon can be seen
only from in front: within 40 degrees of the axis, from up to 3 m, by receivers
that look backwards. So the robot has to turn its tail to every piece of wall
from somewhere in front of it, and that is the whole search:

- SearchMap is a small map the robot draws for itself from the scans. It begins in
  the frame of the odometry, and each scan is fitted onto it before it is drawn,
  because an error of a few per cent adds up in all those turns. Beside what is
  free and what is not it keeps which way each piece of wall faces, and which of
  them the tail has already looked at.
- Seeker drives to the place from which the tail can look at the most wall that
  is left, for the least driving, turns there, and goes on. What is still
  unknown behind a door counts like wall to look at. Once the beacon is in view
  it drives up to it and is done: from there dock_drive can take over.

Poses are (x, y, yaw), from the odometry where they come in, on the map inside.
"""

import math

import numpy as np

from oomwoo_dock.dock_template import inv, mul

CELL = 0.05
BINS = 16                 # directions a wall can face
DRAW_M = 5.0              # scans are drawn up to here
LOOK_M = (0.6, 2.5)       # the beacon reaches 3 m; nearer than 0.6 m the bay hides it
CONE = math.radians(29)   # the beacon's 40 degrees, less half a bin
TAIL = math.radians(20)   # both receivers see it within 25 degrees of astern
WORTH = 8                 # cells of wall: less is not worth a stop
BODY_M = 0.1745
LIDAR_X = 0.0745
RECEIVERS_X = -0.164


def wrap(a):
    """Wrap an angle, or an array of them, to -pi..pi."""
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def grow(mask, cells):
    """Return the mask grown by a disc of so many cells."""
    out = mask.copy()
    for dy in range(-cells, cells + 1):
        dx = int(math.sqrt(cells * cells - dy * dy))
        row = np.zeros_like(mask)
        row[max(0, dy):len(mask) + min(0, dy)] = mask[max(0, -dy):len(mask) - max(0, dy)]
        total = np.cumsum(np.pad(row, ((0, 0), (dx + 1, dx))), axis=1, dtype=np.int32)
        out |= total[:, 2 * dx + 1:] > total[:, :-2 * dx - 1]
    return out


class SearchMap:
    """What the robot has seen since the search began, and what its tail has."""

    def __init__(self, start, size_m=40.0):
        """Begin with an empty map around the pose start."""
        n = int(size_m / CELL)
        self.x0, self.y0 = start[0] - size_m / 2, start[1] - size_m / 2
        self.score = np.zeros((n, n), np.int16)     # above 0 taken, below 0 free
        self.hit = np.zeros((n, n), bool)           # bumped into, the LiDAR can't see it
        self.wall = np.zeros((BINS, n, n), bool)    # faces this way
        self.seen = np.zeros((BINS, n, n), bool)    # a dock facing this way would be known
        self.dull = np.zeros((n, n), bool)          # unknown, and looked at in vain
        self.box = None                             # the part that is drawn: rows, columns
        self.fix = (0.0, 0.0, 0.0)                  # from the odometry's frame to the map's

    def cell(self, x, y):
        """Return (row, column), also of arrays."""
        n = len(self.score) - 1
        return (np.clip((np.asarray(y) - self.y0) / CELL, 0, n).astype(int),
                np.clip((np.asarray(x) - self.x0) / CELL, 0, n).astype(int))

    def point(self, row, col):
        """Return the centre of a cell."""
        return self.x0 + (col + 0.5) * CELL, self.y0 + (row + 0.5) * CELL

    def _fit(self, pose, angles, ranges):
        """Return the pose near this one from which the scan fits best onto the map."""
        off = np.radians(np.arange(-2.0, 2.5, 0.5))
        step = np.arange(-2, 3) * CELL / 2
        x = LIDAR_X + ranges * np.cos(angles)
        y = ranges * np.sin(angles)
        c, s = np.cos(pose[2] + off)[:, None], np.sin(pose[2] + off)[:, None]
        on = self.score[self.cell(                  # (yaw, dx, dy, point)
            (pose[0] + c * x - s * y)[:, None, None] + step[:, None, None],
            (pose[1] + s * x + c * y)[:, None, None] + step[:, None])] > 4
        share = on.mean(axis=3)
        # for no good reason it stays where it is
        share -= 0.01 * (np.abs(np.arange(-4, 5))[:, None, None]
                         + np.abs(np.arange(-2, 3))[:, None] + np.abs(np.arange(-2, 3)))
        i, j, k = np.unravel_index(np.argmax(share), share.shape)
        if share[i, j, k] < 0.4:
            return pose
        return pose[0] + step[j], pose[1] + step[k], pose[2] + off[i]

    def add_scan(self, pose, angles, ranges):
        """Draw a scan; pose is the robot's, the angles are in its frame."""
        good = np.isfinite(ranges) & (ranges > 0.05)
        near = good & (ranges < DRAW_M)
        if near.sum() < 30:
            return                                  # the LiDAR is covered, or starting up
        fitted = self._fit(mul(self.fix, pose), angles[near], ranges[near])
        self.fix, pose = mul(fitted, inv(pose)), fitted
        x = pose[0] + LIDAR_X * math.cos(pose[2])
        y = pose[1] + LIDAR_X * math.sin(pose[2])
        r, a = np.where(good, ranges, 0.0), angles + pose[2]
        c, s = np.cos(a), np.sin(a)

        t = np.arange(0.0, DRAW_M, 0.8 * CELL)
        beam, step = np.nonzero(t[None, :] < (r - CELL)[:, None])
        free = np.zeros_like(self.hit)
        drawn = self.cell(x + t[step] * c[beam], y + t[step] * s[beam])
        free[drawn] = True
        self._widen(*drawn)
        self.score[free] = np.maximum(self.score[free] - 1, -8)
        taken = np.zeros_like(self.hit)
        taken[self.cell(x + (r * c)[near], y + (r * s)[near])] = True
        self.score[taken] = np.minimum(self.score[taken] + 4, 12)

        # which way the walls face: a straight piece of 16 cm or so around each point
        n = len(r)
        k = np.ceil(0.08 * n / (2 * math.pi * np.maximum(r, 0.1))).astype(int)
        i = np.arange(n)
        px, py = r * c, r * s
        before, after = (i - k) % n, (i + k) % n
        dx, dy = px[after] - px[before], py[after] - py[before]
        length = np.hypot(dx, dy) + 1e-9
        bend = np.abs((px - px[before]) * dy - (py - py[before]) * dx) / length
        flat = near & near[before] & near[after] & (length < 0.35) & (bend < 0.03)
        facing = np.arctan2(-dx, dy)                # square to the piece...
        facing = np.where(np.cos(facing) * px + np.sin(facing) * py > 0,
                          facing + math.pi, facing)                 # ...towards the robot
        facing = np.round(facing / (2 * math.pi / BINS)).astype(int) % BINS
        row, col = self.cell(x + px, y + py)
        self.wall[facing[flat], row[flat], col[flat]] = True

        # what the tail looks at: any dock there that faces the robot would show its beacon
        tail = (near & (np.abs(wrap(angles - math.pi)) < TAIL)
                & (r > LOOK_M[0]) & (r < LOOK_M[1]))
        for j in np.nonzero(tail)[0]:
            off = wrap(np.arange(BINS) * 2 * math.pi / BINS - (a[j] + math.pi))
            for b in np.nonzero(np.abs(off) < CONE)[0]:
                self.seen[b, row[j] - 2:row[j] + 3, col[j] - 2:col[j] + 3] = True

    def _widen(self, rows, cols):
        lo = [min(rows.min(), self.box[0].start + 4 if self.box else math.inf),
              min(cols.min(), self.box[1].start + 4 if self.box else math.inf)]
        hi = [max(rows.max(), self.box[0].stop - 5 if self.box else 0),
              max(cols.max(), self.box[1].stop - 5 if self.box else 0)]
        self.box = tuple(slice(int(max(0, a - 4)), int(b + 5)) for a, b in zip(lo, hi))

    def bump(self, pose, side):
        """Block the floor at the bumper: side is 1 left, -1 right, 0 both."""
        a = pose[2] + 0.6 * side
        row, col = self.cell(pose[0] + (BODY_M + 0.03) * math.cos(a),
                             pose[1] + (BODY_M + 0.03) * math.sin(a))
        self.hit[row - 1:row + 2, col - 1:col + 2] = True

    def left(self):
        """Return what there is to look at, as (bin or -1 for unknown floor, row, column)."""
        box = self.box
        score, shift = self.score[box], [[0], [box[0].start], [box[1].start]]
        wall = np.array(np.nonzero(
            self.wall[(slice(None), *box)] & ~self.seen[(slice(None), *box)] & (score > 0)))
        # unknown cells in the middle of unknown ones, beside floor that is free
        edge = np.array(np.nonzero(
            grow(~grow(score != 0, 1), 2) & (score < 0) & ~self.dull[box]))
        return np.concatenate(
            [wall, np.concatenate([np.full((1, edge.shape[1]), -1), edge])], axis=1) + shift

    def views(self, at, left):
        """Return the pairs (i, j): from the point (x, y) at[i] the tail can look at left[:, j]."""
        x, y = self.point(left[1], left[2])
        dx, dy = at[:, :1] - x, at[:, 1:] - y
        d = np.hypot(dx, dy)
        ok = (d > LOOK_M[0]) & (d < LOOK_M[1] - 0.1) & ((left[0] < 0) | (
            np.abs(wrap(np.arctan2(dy, dx) - left[0] * 2 * math.pi / BINS)) < CONE))
        i, j = np.nonzero(ok)
        clear = np.ones(len(i), bool)
        for f in np.linspace(0.0, 1.0, 24):         # 15 cm short of the cell itself
            f = f * (1.0 - 0.15 / d[i, j])
            clear &= self.score[self.cell(at[i, 0] - f * dx[i, j], at[i, 1] - f * dy[i, j])] <= 0
        return i[clear], j[clear]

    def looked(self, pose):
        """Cross off all that can be seen from here: the tail has been all the way round."""
        left = self.left()
        b, row, col = left[:, self.views(np.array([pose[:2]]), left)[1]]
        self.seen[b[b >= 0], row[b >= 0], col[b >= 0]] = True
        self.dull[row[b < 0], col[b < 0]] = True

    def distances(self, pose, margin):
        """
        Return the driving distance (m) from the pose to every cell, inf where it can't go.

        The robot's centre stays so many cells away from everything.
        """
        box = self.box
        taken = (self.score[box] > 0) | self.hit[box]
        known = ~grow(~grow(self.score[box] != 0, 1), 1)    # but for specks between two beams
        tight = ~known | grow(taken, margin)
        slow = grow(taken, margin + 2) & ~tight
        out = np.full(self.score.shape, np.inf)
        row, col = self.cell(pose[0], pose[1])
        row, col = row - box[0].start, col - box[1].start
        # the robot stands where it stands, whatever the map says about it
        yy, xx = np.ogrid[:tight.shape[0], :tight.shape[1]]
        here = ((yy - row) ** 2 + (xx - col) ** 2 <= 16) & ~taken
        slow |= here & tight
        tight &= ~here
        when = np.full(tight.shape, -1)
        when[row, col] = 0
        waves, k, idle = {0: when == 0}, 0, 0
        while idle < 4:                             # a wave front; slow cells pass it on late
            k += 1
            new = np.zeros_like(tight)
            for age, kind in ((1, ~slow), (4, slow)):
                front = waves.get(k - age)
                if front is not None:
                    new |= _next(front & kind, k % 2 == 0)
            new &= ~tight & (when < 0)
            when[new] = k
            waves[k] = new
            waves.pop(k - 5, None)
            idle = 0 if new.any() else idle + 1
        out[box] = np.where(when < 0, np.inf, when * CELL)
        return out

    def path(self, far, x, y):
        """Return the points from the robot to (x, y), downhill in distances()."""
        row, col = self.cell(x, y)
        points = [(x, y)]
        while far[row, col] > 0:
            around = far[row - 1:row + 2, col - 1:col + 2]
            dr, dc = np.unravel_index(np.argmin(around), around.shape)
            if around[dr, dc] >= far[row, col]:
                break
            row, col = row + dr - 1, col + dc - 1
            points.append(self.point(row, col))
        return points[::-1]

    def face(self, x, y, a, far):
        """
        Return the distance from (x, y) in direction a to a wall that faces back, or None.

        Behind the beacon that is the back of the bay. The leg of a chair on the
        way there, which hides nothing, has no face.
        """
        t = np.arange(0.3, far, CELL / 2)
        cells = self.cell(x + t * math.cos(a), y + t * math.sin(a))
        bins = np.abs(wrap(np.arange(BINS) * 2 * math.pi / BINS - a - math.pi)) < CONE
        wall = self.wall[bins][(slice(None), *cells)].any(axis=0) & (self.score[cells] > 0)
        return float(t[np.argmax(wall)]) if wall.any() else None


def _next(front, corners):
    """Return the cells beside the front, across corners too every other time."""
    out = front.copy()
    out[1:] |= front[:-1]
    out[:-1] |= front[1:]
    if corners:
        front = out.copy()
    out[:, 1:] |= front[:, :-1]
    out[:, :-1] |= front[:, 1:]
    return out


class Seeker:
    """Drive until the beacon is in view from near enough to dock."""

    SPEED = 0.2
    SPIN = 0.8
    NEAR_M = 1.15             # from the receivers to the beacon: dock_drive can take over

    def __init__(self, pose):
        """Begin at a pose in the frame of the odometry."""
        self.map = SearchMap(pose)
        self.state = 'LOOK'   # LOOK, GO, BACK, CHECK, FOUND or NOTHING
        self.path = []
        self.turned = 0.0     # since it began to look from here
        self.sign = 1.0
        self.last = pose
        self.beacon = None    # where it is, once it has been in view
        self.bearings = []
        self.scans = 0        # drawn since the last decision
        self.stuck = 0.0      # seconds without getting on
        self.backed = None
        self.banned = []      # goals it could not get to
        self.cut_off = []     # places that see the beacon and have no way to it
        self.margin = 4       # cells from its centre to the nearest obstacle, if possible
        self.todo = None      # what to work out at the next step, standing still

    def scan(self, pose, angles, ranges):
        """Take a scan."""
        self.map.add_scan(pose, angles, ranges)
        self.scans += 1

    def bumped(self, pose, side):
        """Take a contact: block that floor, back off and plan again."""
        if self.state in ('GO', 'LOOK'):
            pose = mul(self.map.fix, pose)
            self.map.bump(pose, side)
            self.backed, self.state = pose, 'BACK'

    def step(self, pose, bearing, dt):
        """Return (v, w) for the next dt seconds; bearing is the beacon's, None if out of view."""
        pose = mul(self.map.fix, pose)
        moved = math.hypot(pose[0] - self.last[0], pose[1] - self.last[1])
        turned = abs(wrap(pose[2] - self.last[2]))
        self.last = pose
        self.stuck = 0.0 if moved > 0.02 * dt or turned > 0.05 * dt else self.stuck + dt
        if self.todo is not None:
            todo, self.todo = self.todo, None
            todo(pose)
            return 0.0, 0.0
        if bearing is not None and not self._cut_off(pose) and (
                self.state == 'LOOK' or self.state == 'GO' and self.beacon is None):
            self.state, self.bearings = 'CHECK', []
        return getattr(self, '_' + self.state.lower())(pose, bearing, turned)

    def _found(self, *_):
        return 0.0, 0.0

    _nothing = _found

    def _check(self, pose, bearing, _turned):
        """Stand still, average the bearing, and see how far it is to the beacon."""
        if bearing is not None:
            self.bearings.append(bearing)
        elif not self.bearings:
            self.state = 'LOOK'
        if len(self.bearings) < 10 and bearing is not None:
            return 0.0, 0.0
        if self.bearings:
            a = pose[2] + math.atan2(np.sin(self.bearings).sum(), np.cos(self.bearings).sum())
            x = pose[0] + RECEIVERS_X * math.cos(pose[2])
            y = pose[1] + RECEIVERS_X * math.sin(pose[2])
            d = self.map.face(x, y, a, 3.2) or 2.0
            self.beacon = (x + d * math.cos(a), y + d * math.sin(a))
            self.light = a + math.pi        # the way its light comes out
            if d <= self.NEAR_M:
                self.state = 'FOUND'
            else:
                self.todo = self._go_near
        return 0.0, 0.0

    def _cut_off(self, pose):
        return any(math.hypot(pose[0] - x, pose[1] - y) < 0.3 for x, y in self.cut_off)

    def _go_near(self, pose):
        """Drive to a place near the beacon that should see it, close to the line of sight."""
        far = self.map.distances(pose, self.margin)
        rows, cols = np.nonzero(np.isfinite(far))
        x, y = self.map.point(rows, cols)
        dx, dy = x - self.beacon[0], y - self.beacon[1]
        d, off = np.hypot(dx, dy), np.abs(wrap(np.arctan2(dy, dx) - self.light))
        for most in (self.NEAR_M - 0.1, self.NEAR_M + 0.3):
            ok = (d > 0.8) & (d < most) & (off < 0.5)
            for f in np.linspace(0.15, 0.9, 16):
                ok[ok] = self.map.score[self.map.cell(
                    self.beacon[0] + f * dx[ok], self.beacon[1] + f * dy[ok])] <= 0
            if ok.any():
                best = np.argmin(np.where(ok, far[rows, cols] + off, np.inf))
                self._drive(self.map.path(far, x[best], y[best]))
                return
        self.cut_off.append(pose[:2])
        self.beacon, self.state = None, 'LOOK'

    def _drive(self, path):
        self.path, self.state, self.stuck, self.scans = path, 'GO', 0.0, 0

    def _look(self, pose, _bearing, turned):
        """Turn the tail past everything that can be seen from here, then choose the next place."""
        self.turned += turned
        if self.stuck > 4.0:                # something holds it: try the other way round
            self.sign, self.stuck = -self.sign, 0.0
        if self.scans >= 2 and self.turned < 2.2 * math.pi:
            self.scans = 0
            here = np.array([pose[:2]])
            if self.beacon is None and len(self.map.views(here, self.map.left())[0]) < WORTH:
                self.turned = math.inf
        if self.turned < 2.2 * math.pi:
            return 0.0, self.sign * self.SPIN
        self.map.looked(pose)
        self.beacon, self.turned = None, 0.0
        self.todo = self._choose
        return 0.0, 0.0

    def _choose(self, pose):
        """Go where the most is left to see for the least time."""
        left = self.map.left()
        thin = max(1, left.shape[1] // 1500)
        for self.margin in (4, 3, 2):               # 20 cm; less only if it is boxed in
            far = self.map.distances(pose, self.margin)
            rows, cols = 5 * np.array(np.nonzero(np.isfinite(far[::5, ::5])))
            at = np.stack(self.map.point(rows, cols), axis=1)
            gain = thin * np.bincount(
                self.map.views(at, left[:, ::thin])[0], minlength=len(at))
            for x, y in self.banned:
                gain[np.hypot(at[:, 0] - x, at[:, 1] - y) < 0.3] = 0
            if gain.max(initial=0) >= WORTH:
                time = far[rows, cols] / self.SPEED + 6.0
                best = np.argmax(np.where(gain >= WORTH, gain / time, 0.0))
                self._drive(self.map.path(far, *at[best]))
                return
        self.state = 'NOTHING'

    def _go_on(self, pose):
        """Return True if the rest of the path is still free."""
        taken = (self.map.score > 0) | self.map.hit
        row, col = self.map.cell(*np.array(self.path[:12]).T)
        near = self.margin - 1
        for dr in (-near, 0, near):
            for dc in (-near, 0, near):
                blocked = taken[row + dr, col + dc]
                x, y = self.map.point(row + dr, col + dc)
                if (blocked & (np.hypot(x - pose[0], y - pose[1]) > 0.25)).any():
                    return False
        return True

    def _again(self, pose):
        """Plan the way to the same place anew."""
        goal = self.path[-1]
        far = self.map.distances(pose, self.margin)
        if np.isfinite(far[self.map.cell(*goal)]):
            self._drive(self.map.path(far, *goal))
        else:
            self._arrive(pose)

    def _arrive(self, pose):
        """Begin to look around, towards the beacon if it has been in view."""
        self.path, self.turned, self.scans, self.state = [], 0.0, 0, 'LOOK'
        if self.beacon is not None:
            astern = math.atan2(pose[1] - self.beacon[1], pose[0] - self.beacon[0])
            self.sign = math.copysign(1.0, wrap(astern - pose[2]))

    def _go_to(self, pose, goal):
        """Return (v, w) towards a point: turn first, then drive."""
        err = wrap(math.atan2(goal[1] - pose[1], goal[0] - pose[0]) - pose[2])
        w = max(-1.0, min(1.0, 2.0 * err))
        return (0.0 if abs(err) > 0.5 else self.SPEED * math.cos(err)), w

    def _go(self, pose, *_):
        """Go on along the path."""
        while len(self.path) > 1 and math.hypot(
                self.path[0][0] - pose[0], self.path[0][1] - pose[1]) < 0.2:
            self.path.pop(0)
        if math.hypot(self.path[0][0] - pose[0], self.path[0][1] - pose[1]) < 0.06:
            self._arrive(pose)
            return 0.0, 0.0
        if self.stuck > 4.0:
            self.banned.append(self.path[-1])
            self._arrive(pose)
            return 0.0, 0.0
        if self.scans >= 2:
            self.scans = 0
            if not self._go_on(pose):
                self.todo = self._again
                return 0.0, 0.0
        return self._go_to(pose, self.path[0])

    def _back(self, pose, *_):
        """Back off from what it touched."""
        if (math.hypot(pose[0] - self.backed[0], pose[1] - self.backed[1]) > 0.12
                or self.stuck > 2.0):
            self.stuck, self.state = 0.0, 'LOOK'
            self.todo = self._again if self.path else None
            return 0.0, 0.0
        return -0.1, 0.0
