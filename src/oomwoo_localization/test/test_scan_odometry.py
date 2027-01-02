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
"""A robot in a drawn room, whose wheels do not always say what it does."""

import math

from geometry_msgs.msg import TransformStamped

from nav_msgs.msg import Odometry

import numpy as np

from oomwoo_localization.scan_odometry import ScanOdometry
from oomwoo_localization.scan_odometry_node import ScanOdometryNode

import pytest

import rclpy
from rclpy.qos import qos_profile_sensor_data

from sensor_msgs.msg import LaserScan

LIDAR = (0.07, 0.0, 0.0)
ANGLES = np.arange(360) * math.radians(1.0)
# a room of 5 x 4 m with a cupboard and a chair leg, as line segments
ROOM = np.array([(0, 0, 5, 0), (5, 0, 5, 4), (5, 4, 0, 4), (0, 4, 0, 0),
                 (3, 3, 5, 3), (3, 3, 3, 4), (1, 1, 1.1, 1), (1.1, 1, 1.1, 1.1),
                 (1.1, 1.1, 1, 1.1), (1, 1.1, 1, 1)], float)
CORRIDOR = np.array([(-50, 0, 50, 0), (-50, 1.2, 50, 1.2)], float)


def see(walls, x, y, angles):
    """Return the range from x, y (one place for all, or one each) at each angle."""
    c, s = np.cos(angles)[:, None], np.sin(angles)[:, None]
    ax, ay = walls[:, 0] - np.reshape(x, (-1, 1)), walls[:, 1] - np.reshape(y, (-1, 1))
    ex, ey = walls[:, 2] - walls[:, 0], walls[:, 3] - walls[:, 1]
    det = c * ey - s * ex
    with np.errstate(divide='ignore', invalid='ignore'):
        r, k = (ax * ey - ay * ex) / det, (ax * s - ay * c) / det
    r[~((k >= 0) & (k <= 1) & (r > 0))] = np.inf
    return r.min(1)


class Robot:
    """Moves one way and lets the wheels tell another; 50 Hz wheels, 5 Hz LiDAR."""

    def __init__(self, walls=ROOM, x=2.0, y=2.0, heading=0.3, spin=0.0, people=None):
        self.odometry, self.walls, self.people = ScanOdometry(), walls, people
        self.true, self.wheels = np.array([x, y, heading]), np.zeros(3)
        self.start, self.n, self.spin = self.true.copy(), 0, spin
        self.noise = np.random.default_rng(1)
        self.trail = []
        self.go(0.5)                                    # the first scans

    def scan(self):
        """Measure the ranges, all at once or while the LiDAR turns (spin s a turn)."""
        t = self.n * 0.02
        after = ANGLES / (2 * math.pi) * self.spin
        past = np.array(self.trail)
        p = np.stack([np.interp(t - self.spin + after, past[:, 0], past[:, c])
                      for c in (1, 2, 3)], 1)
        x = p[:, 0] + LIDAR[0] * np.cos(p[:, 2])
        y = p[:, 1] + LIDAR[0] * np.sin(p[:, 2])
        walls = self.walls if self.people is None else np.vstack([self.walls, self.people(t)])
        r = see(walls, x, y, ANGLES + p[:, 2]) + self.noise.normal(0, 0.01, 360)
        hit = (r > 0.1) & (r < 10) & (self.noise.random(360) > 0.05)
        self.odometry.on_scan(t - self.spin, r[hit], ANGLES[hit], LIDAR,
                              after[hit] if self.spin else None)

    def go(self, seconds, true=(0.0, 0.0, 0.0), wheels=(0.0, 0.0)):
        """Move by (ahead, left, turn) a second; the wheels tell (ahead, turn)."""
        for _ in range(round(seconds / 0.02)):
            self.n += 1
            for pose, (v, left, w) in (
                    (self.true, true), (self.wheels, (wheels[0], 0.0, wheels[1]))):
                h = pose[2] + 0.01 * w
                pose += 0.02 * np.array([v * math.cos(h) - left * math.sin(h),
                                         v * math.sin(h) + left * math.cos(h), w])
            self.trail.append([self.n * 0.02, *self.true])
            self.odometry.on_wheels(self.n * 0.02, *self.wheels)
            if self.n % 10 == 0 and self.n * 0.02 > self.spin + 0.05:
                self.scan()
        # how far off it is at the last scan: after that the wheels have the word again
        t, pose = self.odometry._last[:2]
        past = np.array(self.trail)
        d = np.array([np.interp(t, past[:, 0], past[:, c]) for c in (1, 2, 3)]) - self.start
        c, s = math.cos(self.start[2]), math.sin(self.start[2])
        off = pose - (c * d[0] + s * d[1], c * d[1] - s * d[0], d[2])
        return math.hypot(off[0], off[1]), abs(math.degrees(off[2]))


@pytest.mark.parametrize('spin', [0.0, 0.2])
def test_while_the_wheels_roll_nothing_gets_worse(spin):
    robot = Robot(spin=spin)
    for v, w in ((0.3, 0.0), (0.0, 1.0), (0.25, -0.5), (-0.1, 0.0), (0.2, 0.8)):
        way, turn = robot.go(2.5, (v, 0.0, w), (v, w))
    assert way < 0.02 and turn < 0.5


@pytest.mark.parametrize('spin', [0.0, 0.2])
def test_wheels_that_spin_on_the_spot(spin):
    robot = Robot(spin=spin)
    robot.go(1.0, (0.3, 0.0, 0.0), (0.3, 0.0))
    way, turn = robot.go(10.0, wheels=(0.35, 0.0))      # 3.5 m, pushing at a sofa
    assert way < 0.02 and turn < 0.5
    way, turn = robot.go(10.0, wheels=(0.0, 1.0))       # turning against a chair leg
    assert way < 0.02 and turn < 0.5


def test_a_slip_goes_on_between_the_scans():
    robot = Robot()
    robot.go(1.0, wheels=(0.35, 0.5))
    stood = robot.odometry.pose.copy()
    for _ in range(50):                                 # never as if it drove off
        robot.go(0.02, wheels=(0.35, 0.5))
        assert robot.odometry.pose == pytest.approx(stood, abs=0.02)
    robot.go(0.5, (-0.2, 0.0, 0.0), (-0.2, 0.0))        # backwards nothing holds it
    assert robot.odometry.pose[0] == pytest.approx(stood[0] - 0.1, abs=0.02)


def test_a_push_that_the_wheels_do_not_feel():
    way, turn = Robot().go(5.0, (0.0, 0.08, 0.15), (0.0, 0.6))
    assert way < 0.02 and turn < 0.5


def test_half_a_slip():
    robot = Robot(x=1.0, heading=0.0)
    way, turn = robot.go(8.0, (0.12, 0.0, 0.0), (0.3, 0.0))
    assert way < 0.02 and turn < 0.5


def test_along_a_bare_corridor_the_wheels_know_the_way():
    robot = Robot(walls=CORRIDOR, x=0.0, y=0.6, heading=0.0)
    way, turn = robot.go(10.0, (0.3, 0.0, 0.0), (0.3, 0.0))
    assert way < 0.15 and turn < 1.0                    # 3 m; the scans only add noise


def test_somebody_walks_past():
    def legs(t):
        x = 0.5 + 0.8 * (t % 4.0)
        return np.array([(x, 1.2, x + 0.12, 1.2), (x + 0.3, 1.3, x + 0.42, 1.3),
                         (x, 1.2, x, 1.32), (x + 0.12, 1.2, x + 0.12, 1.32)])
    way, turn = Robot(people=legs).go(6.0, wheels=(0.3, 0.0))
    assert way < 0.02 and turn < 0.5


def test_without_scans_it_says_what_the_wheels_say():
    odometry = ScanOdometry()
    for n in range(500):
        odometry.on_wheels(n * 0.02, 0.006 * n, 0.0, 0.0)
    assert odometry.pose == pytest.approx([0.006 * 499, 0.0, 0.0])
    assert len(odometry._said) < 200                    # and keeps nothing for ever


def test_a_late_scan_and_a_long_gap():
    robot = Robot()
    before = robot.odometry.pose.copy()
    robot.odometry.on_scan(0.5, np.full(360, 1.0), ANGLES, LIDAR)       # from the past
    assert robot.odometry.pose == pytest.approx(before)
    robot.odometry._last = (robot.n * 0.02 - 5.0, *robot.odometry._last[1:])
    robot.go(0.2, (0.3, 0.0, 0.0), (0.3, 0.0))                          # nothing to compare
    assert robot.odometry.pose[0] == pytest.approx(before[0] + 0.06, abs=0.01)


@pytest.fixture
def node():
    rclpy.init(domain_id=96)
    n = ScanOdometryNode()
    yield n
    n.destroy_node()
    rclpy.shutdown()


def test_it_hears_drivers_that_send_best_effort(node):
    pub = node.create_publisher(Odometry, 'wheel_odom', qos_profile_sensor_data)
    heard = []
    node.odometry.on_wheels = lambda *a: heard.append(a)
    for _ in range(100):
        pub.publish(Odometry())
        rclpy.spin_once(node, timeout_sec=0.05)
        if heard:
            break
    assert heard


def test_the_node(node):
    sent = []
    node.pub.publish = sent.append
    place = TransformStamped()
    place.header.frame_id, place.child_frame_id = 'base_footprint', 'base_scan'
    place.transform.translation.x, place.transform.rotation.w = LIDAR[0], 1.0
    for n in range(1, 251):                             # 5 s: the wheels turn, the robot stands
        odom = Odometry()
        odom.header.stamp.sec, odom.header.stamp.nanosec = n // 50, n % 50 * 20000000
        odom.pose.pose.position.x = 0.006 * n
        odom.pose.pose.orientation.w = 1.0
        odom.twist.twist.linear.x = 0.3
        if n % 10 == 0:
            scan = LaserScan(angle_increment=math.radians(1.0), range_min=0.1, range_max=10.0)
            scan.header.stamp, scan.header.frame_id = odom.header.stamp, 'base_scan'
            scan.ranges = see(ROOM, 2.07, 2.0, ANGLES).tolist()
            node._on_scan(scan)                         # nobody has said where the LiDAR is
            if n == 50:
                assert node.scan is None
                node.buffer.set_transform_static(place, 'test')
        node._on_wheels(odom)
    assert len(sent) == 250 and sent[-1].header.frame_id == 'odom'
    assert sent[60].pose.pose.position.x > 0.3          # as the wheels have it
    assert sent[-1].pose.pose.position.x < 0.45         # and no further since the first scans
    assert sent[-1].twist.twist.linear.x == pytest.approx(0.3)
