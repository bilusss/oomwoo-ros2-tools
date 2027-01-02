# Copyright 2026 makerspet.com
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
The odometry of a robot whose wheels slip, put right by its LiDAR (no ROS here).

Between two scans ScanOdometry follows the wheels. A new scan is compared with
one that it kept from a moment ago: each point is moved by what the wheels say,
and should then lie on the wall that the kept scan saw in that direction. How
far off the points are tells how far the robot really went and turned.

The wheels are the better of the two while they roll, so their word is one more
measurement, and it weighs as much as all beams together. But the further the
beams disagree with it, the less it weighs, and a slip drops out. Along a bare
corridor the walls say nothing about the way, and the word of the wheels is all
there is.
"""

import math

import numpy as np


def relative(a, b):
    """Pose b as pose a sees it; a pose is (x, y, heading)."""
    c, s = math.cos(a[2]), math.sin(a[2])
    dx, dy = b[0] - a[0], b[1] - a[1]
    return np.array([c * dx + s * dy, c * dy - s * dx, b[2] - a[2]])


def compose(a, b):
    """Go from pose a by the motion b."""
    c, s = math.cos(a[2]), math.sin(a[2])
    return np.array([a[0] + c * b[0] - s * b[1], a[1] + s * b[0] + c * b[1], a[2] + b[2]])


class Scan:
    """The points of a scan in the frame of the robot, and the wall under each."""

    def __init__(self, points, lidar, step):
        """Take the place of the LiDAR on the robot, and the angle between two beams."""
        bearing = np.arctan2(points[:, 1] - lidar[1], points[:, 0] - lidar[0])
        order = np.argsort(bearing)
        self.points, self.lidar = points[order], lidar
        self.bearing = bearing[order]
        n = len(order)
        self.normal, self.wall = np.zeros((n, 2)), np.zeros(n, bool)
        if n < 5:
            return
        # the line through the second neighbour on either side
        a, b = np.roll(self.points, 2, 0), np.roll(self.points, -2, 0)
        d = b - a
        length = np.maximum(np.hypot(d[:, 0], d[:, 1]), 1e-9)
        self.normal = np.stack([-d[:, 1], d[:, 0]], 1) / length[:, None]
        away = np.hypot(*(self.points - lidar).T)
        # no wall where the range jumps, nor at a corner
        self.wall = length < np.maximum(0.06, 10.0 * step * away)
        self.wall &= np.abs(((self.points - (a + b) / 2.0) * self.normal).sum(1)) < 0.03

    def nearest(self, points):
        """Return, for each point, the index of the beam closest to its bearing."""
        b = np.arctan2(points[:, 1] - self.lidar[1], points[:, 0] - self.lidar[0])
        i = np.searchsorted(self.bearing, b)
        before, after = self.bearing[i - 1], self.bearing[i % len(self.bearing)]
        closer = np.abs(np.remainder(b - before + math.pi, 2 * math.pi) - math.pi) \
            < np.abs(np.remainder(after - b + math.pi, 2 * math.pi) - math.pi)
        return np.where(closer, i - 1, i) % len(self.bearing)


class ScanOdometry:
    """Call on_wheels and on_scan as the messages come in; pose is the result."""

    def __init__(self, sigma_scan=0.02, sigma_way=0.002, sigma_turn=0.004,
                 reach=0.10, min_beams=30, max_gap=1.0, keep=(0.2, 0.35)):
        self.sigma_scan = sigma_scan        # m, a beam from its wall
        self.sigma_wheels = np.array([sigma_way, sigma_way, sigma_turn])
        self.reach = reach                  # m, a beam further from the wall does not count
        self.min_beams = min_beams
        self.max_gap = max_gap              # s, scans further apart are not compared
        self.keep = keep                    # m, rad: further than that, a new scan is kept
        self.pose = np.zeros(3)
        self.grip = np.ones(3)              # how much of the word of the wheels was true
        self._way = np.zeros(3)             # and for which way of turning them
        self._wheels = None                 # the last message of the wheels: time, pose
        self._said = []                     # [t, pose, pose of the wheels] since the last scan
        self._last = None                   # the last scan: the same three
        self._kept = None                   # the Scan to compare with, and its pose

    def on_wheels(self, t, x, y, heading):
        """Go on by what the wheels did since their last message."""
        now = np.array([x, y, heading])
        if self._wheels is not None:
            if t <= self._wheels[0]:
                return
            d = relative(self._wheels[1], now)
            d[2] = math.remainder(d[2], 2 * math.pi)
            now[2] = self._wheels[1][2] + d[2]
            # wheels that slipped until the last scan still do, unless they turn back
            self.pose = compose(self.pose, np.where(d * self._way > 0.0, self.grip, 1.0) * d)
        self._wheels = t, now
        self._said.append([t, *self.pose, *now])
        if t - self._said[0][0] > 2 * self.max_gap:     # no scans: keep the list short
            self._said = [s for s in self._said if t - s[0] <= self.max_gap]

    def at(self, t):
        """Return where the robot was at the time t (or at each of several)."""
        return self._at(t, (1, 2, 3))

    def _at(self, t, columns):
        said = np.array(self._said)
        return np.stack([np.interp(t, said[:, 0], said[:, c]) for c in columns], -1)

    def on_scan(self, t, ranges, angles, lidar, after=None):
        """
        Compare a scan with the kept one, and take back what the wheels slipped.

        Call it once the wheels have been heard up to the end of the scan. ranges
        and angles are those of the beams that hit something, lidar is the place of
        the LiDAR on the robot (x, y, heading). after says how long after t each
        beam was measured, if the LiDAR turns and does not see all at once.
        """
        points = np.stack([lidar[0] + ranges * np.cos(angles + lidar[2]),
                           lidar[1] + ranges * np.sin(angles + lidar[2])], 1)
        if len(points) < self.min_beams:
            return
        times = np.full(len(points), t) if after is None else t + after
        t = times.max()                     # from here on: the end of the scan
        if not self._said or times.min() < self._said[0][0] - 0.02 or t > self._said[-1][0]:
            return
        here, wheels = self._at(t, (1, 2, 3)), self._at(t, (4, 5, 6))
        last, self._last = self._last, (t, here, wheels)
        # the points as the robot sees them from where it is now, if the wheels are right
        points = self._move(points, [relative(wheels, w) for w in self._at(times, (4, 5, 6))]
                            if after is not None else np.zeros((len(points), 3)))
        step = np.median(np.abs(np.diff(angles)))
        if last is None or not 0.0 < t - last[0] <= self.max_gap:
            self._kept = Scan(points, np.array(lidar[:2]), step), here
            return
        kept, origin = self._kept
        # a slip grows from the last scan on: the later a beam, the more of it is in there
        share = np.clip((times - last[0]) / (t - last[0]), 0.0, 1.0)[:, None]
        before, rolled = relative(origin, last[1]), relative(last[2], wheels)
        told = relative(origin, compose(last[1], rolled))
        # how well the last pose is known: the end of a scan that takes time less well
        sure = 1.0 / (0.002 if after is None else 0.02) ** 2
        seen = self._match(kept, points, share, before, told, relative(origin, here), sure)
        true = compose(origin, seen)
        self._said = [[t, *true, *wheels]] + [
            [s[0], *compose(true, relative(here, s[1:4])), *s[4:]] for s in self._said if s[0] > t]
        self.pose = np.array(self._said[-1][1:4])
        self._last = t, true, wheels
        went = relative(last[1], true)
        slipped = (rolled != 0.0) & (
            np.abs(rolled - went) > np.maximum((0.01, 0.01, 0.02), np.abs(rolled) / 2.0))
        self._way = np.where(slipped, np.sign(rolled), 0.0)
        self.grip = np.clip(went / np.where(slipped, rolled, 1.0), 0.0, 1.0)
        if math.hypot(seen[0], seen[1]) > self.keep[0] or abs(seen[2]) > self.keep[1]:
            points = self._move(points, told + share * (seen - told))
            points = (points - seen[:2]) @ np.array(
                [[math.cos(seen[2]), -math.sin(seen[2])], [math.sin(seen[2]), math.cos(seen[2])]])
            self._kept = Scan(points, np.array(lidar[:2]), step), true

    @staticmethod
    def _move(points, poses):
        """Return each point as seen from outside, its robot being at its own pose."""
        x, y, heading = np.asarray(poses).T
        c, s = np.cos(heading), np.sin(heading)
        return np.stack([x + c * points[:, 0] - s * points[:, 1],
                         y + s * points[:, 0] + c * points[:, 1]], 1)

    def _match(self, kept, points, share, before, wheels, guess, sure):
        """
        Return where the robot is, as seen from the kept scan.

        before is where it was at the last scan, wheels where it is if the wheels
        rolled since then, and guess if they went on slipping as before.
        """
        if kept.wall.sum() < self.min_beams:
            return guess
        best = self._fit(kept, points, share, wheels, wheels, sure)
        moved = np.abs(best[1] - wheels) > (0.01, 0.01, 0.02)
        if best[0] > 0.5 or moved.any():
            # the wheels may have turned far while the robot stood: start from there too
            for start in (guess, (before + wheels) / 2.0, before):
                other = self._fit(kept, points, share, wheels, start, sure)
                if other[0] < best[0] - 0.02:
                    best = other
        return best[1] if best[2] >= self.min_beams else guess

    def _fit(self, kept, points, share, wheels, start, sure):
        """Least squares from start: (how badly it fits, the pose, beams used)."""
        # two unknowns: how wrong the pose at the last scan was, and the one of the wheels now
        d0, d1 = np.zeros(3), np.array(start, float) - wheels
        for k in range(10):
            poses = wheels + (1.0 - share) * d0 + share * d1
            p = self._move(points, poses)
            arm = p - poses[:, :2]
            i = kept.nearest(p)
            n = kept.normal[i]
            off = ((p - kept.points[i]) * n).sum(1)
            wall = kept.wall[i]
            use = wall & (np.abs(off) < self.reach * (2.5 if k < 2 else 1.0))
            # Cauchy weights, for the beams and for the wheels: what fits badly counts little
            w = use / (self.sigma_scan ** 2 + off ** 2)
            # the beams speak first: if the wheels had their full say from the start,
            # the fit would stay with them
            h = np.array([1e3, 1e3, 1e2]) if k < 5 else \
                1.0 / (self.sigma_wheels ** 2 + (d1 - d0) ** 2)
            j = np.stack([n[:, 0], n[:, 1], n[:, 1] * arm[:, 0] - n[:, 0] * arm[:, 1]], 1)
            j = np.hstack([(1.0 - share) * j, share * j])
            a = (j * w[:, None]).T @ j
            b = -(j * (w * off)[:, None]).sum(0)
            a += np.block([[np.diag(sure + h), -np.diag(h)], [-np.diag(h), np.diag(h)]])
            b -= np.concatenate([sure * d0 - h * (d1 - d0), h * (d1 - d0)])
            d = np.linalg.solve(a, b)
            d0, d1 = d0 + d[:3], d1 + d[3:]
            if k > 5 and np.abs(d).max() < 2e-4:
                break
        far = math.log1p((self.reach / self.sigma_scan) ** 2)
        bad = np.where(use, np.log1p((off / self.sigma_scan) ** 2), far)[wall]
        return (bad.mean() if len(bad) else far), wheels + d1, int(use.sum())
