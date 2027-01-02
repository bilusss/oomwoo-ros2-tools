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
Drive around until the dock's beacon is in view from near enough to dock.

For a robot that does not know where it is: it needs no map and no pose in one,
only the LiDAR, the odometry, the bumpers and the beacon. dock_search.py has the
search itself. After FOUND the robot stands still with its tail to the dock, and
dock_drive can take over.

  subscribes  scan              sensor_msgs/LaserScan  (SensorData QoS)
  subscribes  odom              nav_msgs/Odometry
  subscribes  ~/beacon_bearing  std_msgs/Float32  (radians, base_link axes, from
                                                   the receivers, while in view)
  subscribes  bumper_left/contact, bumper_right/contact
                                ros_gz_interfaces/Contacts
  subscribes  ~/enable          std_msgs/Bool     (each True begins a new search)
  publishes   cmd_vel           geometry_msgs/Twist  (only while it searches)
  publishes   ~/state           std_msgs/String   IDLE SEARCHING FOUND NOTHING
"""

import collections
import math

from geometry_msgs.msg import Twist

from nav_msgs.msg import Odometry

import numpy as np

from oomwoo_dock.dock_search import Seeker

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data

from ros_gz_interfaces.msg import Contacts

from sensor_msgs.msg import LaserScan

from std_msgs.msg import Bool, Float32, String

PERIOD = 0.1


class DockSearch(Node):
    """Feed the search with what the robot sees, and drive as it says."""

    def __init__(self) -> None:
        """Set up the interfaces; ~/enable begins a search."""
        super().__init__('dock_search')
        self.seeker = None
        self.state = None
        self.poses = collections.deque(maxlen=100)      # (time, pose) from the odometry
        self.bearing = None
        self.bearing_t = -math.inf
        self.cmd_pub = self.create_publisher(Twist, 'cmd_vel', 10)
        self.state_pub = self.create_publisher(String, '~/state', 10)
        self.create_subscription(
            LaserScan, 'scan', self._on_scan, qos_profile_sensor_data)
        self.create_subscription(Odometry, 'odom', self._on_odom, 10)
        self.create_subscription(Float32, '~/beacon_bearing', self._on_bearing, 10)
        self.create_subscription(Bool, '~/enable', self._on_enable, 10)
        self.bumped = set()
        for side in ('left', 'right'):
            self.create_subscription(
                Contacts, f'bumper_{side}/contact',
                lambda msg, side=side: msg.contacts and self.bumped.add(side), 10)
        self.create_timer(PERIOD, self._tick)
        self._set_state('IDLE')

    def _now(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _set_state(self, state) -> None:
        if state != self.state:
            self.state = state
            self.state_pub.publish(String(data=state))
            self.get_logger().info('state -> ' + state)

    def _on_enable(self, msg: Bool) -> None:
        if self.state == 'SEARCHING':
            self.cmd_pub.publish(Twist())
        self.seeker = Seeker(self.poses[-1][1]) if msg.data and self.poses else None
        self.bumped.clear()
        self._set_state('SEARCHING' if self.seeker else 'IDLE')

    def _on_odom(self, msg: Odometry) -> None:
        q, p = msg.pose.pose.orientation, msg.pose.pose.position
        self.poses.append((
            msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9,
            (p.x, p.y, math.atan2(2.0 * (q.w * q.z + q.x * q.y),
                                  1.0 - 2.0 * (q.y * q.y + q.z * q.z)))))

    def _on_bearing(self, msg: Float32) -> None:
        self.bearing, self.bearing_t = msg.data, self._now()

    def _on_scan(self, msg: LaserScan) -> None:
        if self.state != 'SEARCHING' or not self.poses:
            return
        # where the robot was then: it may have turned by 10 degrees since
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        pose = min(self.poses, key=lambda p: abs(p[0] - t))[1]
        ranges = np.asarray(msg.ranges, dtype=float)
        ranges[ranges < msg.range_min] = math.nan
        self.seeker.scan(
            pose, msg.angle_min + np.arange(len(ranges)) * msg.angle_increment, ranges)

    def _tick(self) -> None:
        if self.state != 'SEARCHING':
            return
        pose = self.poses[-1][1]
        if self.bumped:
            self.seeker.bumped(pose, ('left' in self.bumped) - ('right' in self.bumped))
            self.bumped.clear()
        fresh = self._now() - self.bearing_t < 2.0 * PERIOD
        twist = Twist()
        twist.linear.x, twist.angular.z = map(float, self.seeker.step(
            pose, self.bearing if fresh else None, PERIOD))
        self.cmd_pub.publish(twist)
        if self.seeker.state in ('FOUND', 'NOTHING'):
            self._set_state(self.seeker.state)


def main(args=None) -> None:
    """Spin the search until shutdown."""
    rclpy.init(args=args)
    node = DockSearch()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
