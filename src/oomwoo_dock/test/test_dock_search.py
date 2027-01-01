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

import math

import numpy as np

from oomwoo_dock.dock_harness import ray
from oomwoo_dock.dock_search import (
    BODY_M, grow, LIDAR_X, RECEIVERS_X, SearchMap, Seeker, wrap)
from oomwoo_dock.dock_template import inv, mul

import pytest

ANGLES = np.arange(360) * 2.0 * math.pi / 360
BEACON = 0.235                  # from the dock's mouth into the bay


def box(x0, y0, x1, y1):
    return [((x0, y0), (x1, y0)), ((x1, y0), (x1, y1)), ((x1, y1), (x0, y1)), ((x0, y1), (x0, y0))]


class Flat:
    """Two rooms of 4 x 4 m with a door between them, and a dock in the right one."""

    def __init__(self, dock=(7.66, 1.0, 0.0), low=()):
        x, y, yaw = self.dock = dock
        c, s = math.cos(yaw), math.sin(yaw)
        self.walls = box(0, 0, 8, 4) + box(3.95, 0, 4.05, 2.6) + box(3.95, 3.5, 4.05, 4)
        self.walls += box(1.0, 2.0, 1.6, 2.6)                   # a cupboard
        for v0, v1, u0 in ((0.2, 0.23, 0.0), (-0.23, -0.2, 0.0), (-0.2, 0.2, 0.24)):
            pts = [(x + c * u - s * v, y + s * u + c * v)
                   for u, v in ((u0, v0), (0.34, v0), (0.34, v1), (u0, v1))]
            self.walls += list(zip(pts, pts[1:] + pts[:1]))
        self.low = [box(*b) for b in low]                       # the LiDAR looks over these

    def scan(self, pose):
        x, y, yaw = mul(pose, (LIDAR_X, 0.0, 0.0))
        walls = [((a[0] - x, a[1] - y), (b[0] - x, b[1] - y)) for a, b in self.walls]
        return np.array([ray(walls, [], yaw + a) for a in ANGLES])

    def bearing(self, pose):
        """Return the beacon's, from the receivers, if nothing is in the way."""
        beacon = mul(self.dock, (BEACON, 0.0, 0.0))[:2]
        x, y, yaw = mul(pose, (RECEIVERS_X, 0.0, 0.0))
        d, to = math.dist((x, y), beacon), math.atan2(beacon[1] - y, beacon[0] - x)
        walls = [((a[0] - x, a[1] - y), (b[0] - x, b[1] - y)) for a, b in self.walls]
        if (d > 3.0 or abs(wrap(to - self.dock[2])) > math.radians(40)
                or abs(wrap(to - yaw - math.pi)) > math.radians(25)
                or ray(walls, [], to) < d - 0.01):
            return None
        return wrap(to - yaw)

    def touches(self, pose):
        """Return the side of the contact (see bumped), or None."""
        for a, b in self.walls + [side for thing in self.low for side in thing]:
            ax, ay, bx, by = *a, *b
            f = ((pose[0] - ax) * (bx - ax) + (pose[1] - ay) * (by - ay)) / (
                math.dist(a, b) ** 2)
            f = min(1.0, max(0.0, f))
            x, y = ax + f * (bx - ax) - pose[0], ay + f * (by - ay) - pose[1]
            if math.hypot(x, y) < BODY_M:
                return wrap(math.atan2(y, x) - pose[2])
        return None


def search(flat, pose, seconds=600.0, error=0.0):
    """
    Let a robot search whose odometry has its own idea of zero, and counts turns wrong by error.

    Returns (seeker, pose, seconds, bumps).
    """
    odom = mul((5.0, -3.0, 2.0), pose)
    seeker, dt, bumps = Seeker(odom), 0.1, 0
    v = w = 0.0
    for k in range(int(seconds / dt)):
        new = (pose[0] + v * dt * math.cos(pose[2]), pose[1] + v * dt * math.sin(pose[2]),
               wrap(pose[2] + w * dt))
        side = flat.touches(new)
        if side is not None:
            new = (*pose[:2], new[2])
            bumps += 1
            if v > 0 and abs(side) < math.pi / 2:
                seeker.bumped(odom, 0 if abs(side) < 0.2 else math.copysign(1, side))
        move = mul(inv(pose), new)
        odom = mul(odom, (move[0], move[1], move[2] * (1.0 + error)))
        pose = new
        if k % 4 == 0:                                          # fewer than in Gazebo, to be quick
            seeker.scan(odom, ANGLES, flat.scan(pose))
        v, w = seeker.step(odom, flat.bearing(pose), dt)
        if seeker.state in ('FOUND', 'NOTHING'):
            break
    return seeker, pose, k * dt, bumps


@pytest.mark.parametrize('start', [(0.5, 0.5, 0.0), (2.5, 3.5, 2.0), (6.0, 3.5, -1.0)])
def test_it_finds_the_dock_from_anywhere(start):
    flat = Flat()
    seeker, pose, seconds, bumps = search(flat, start)
    assert seeker.state == 'FOUND' and not bumps and seconds < 300
    # near enough for dock_drive, in the light of the beacon, with the tail to it
    at = mul(inv(flat.dock), pose)
    assert math.dist(at[:2], (BEACON, 0.0)) < 1.4 and flat.bearing(pose) is not None


def test_it_corrects_an_odometry_that_counts_turns_wrong():
    flat = Flat()
    flat.bearing = lambda _pose: None                           # so that it goes on for long
    start = (0.5, 0.5, 0.0)
    seeker, pose, seconds, _ = search(flat, start, error=0.05)
    assert seeker.state == 'NOTHING' and seconds > 100
    # on its map it is where it should be, in spite of some 90 degrees of error by now
    there = mul((5.0, -3.0, 2.0), pose)
    here = seeker.last
    assert math.dist(here[:2], there[:2]) < 0.1 and abs(wrap(here[2] - there[2])) < 0.05
    assert abs(wrap(seeker.map.fix[2])) > 0.5


def test_it_gets_round_what_the_lidar_does_not_see():
    # a board of 1.2 m just behind the door
    flat = Flat(low=[(4.6, 2.5, 4.65, 3.7)])
    seeker, pose, _, bumps = search(flat, (2.5, 3.0, 0.0))
    assert seeker.state == 'FOUND' and bumps
    assert mul(inv(flat.dock), pose)[0] < 0


def test_it_says_when_there_is_no_dock():
    flat = Flat()
    flat.bearing = lambda _pose: None
    seeker, _, seconds, _ = search(flat, (0.5, 0.5, 0.0))
    assert seeker.state == 'NOTHING' and seconds < 599
    # and by then the tail has looked at nearly all of the walls
    walls = (seeker.map.wall & (seeker.map.score > 0)).any(axis=0)
    assert seeker.map.left().shape[1] < 0.25 * walls.sum()


def test_only_the_tail_looks_and_only_from_in_front():
    flat = Flat()
    for yaw, seen in ((math.pi, True), (0.0, False), (math.pi / 2, False)):
        m = SearchMap((0.0, 0.0, 0.0))
        m.add_scan((6.5, 1.0, yaw), ANGLES, flat.scan((6.5, 1.0, yaw)))
        row, col = m.cell(*mul(flat.dock, (0.24, 0.0, 0.0))[:2])
        window = slice(row - 1, row + 2), slice(col - 1, col + 2)
        assert m.wall[(8, *window)].any()                       # the bay's back faces -x
        assert m.seen[(8, *window)].any() == seen
        assert not m.seen[(0, *window)].any()                   # and its other side was not seen


def test_grow_is_a_disc():
    mask = np.zeros((21, 21), bool)
    mask[10, 10] = mask[0, 0] = True
    rows, cols = np.nonzero(grow(mask, 4))
    near = np.minimum(np.hypot(rows - 10, cols - 10), np.hypot(rows, cols))
    assert near.max() <= 4.0 and grow(mask, 4)[10, 14] and grow(mask, 4)[13, 12]
