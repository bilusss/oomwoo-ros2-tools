#!/usr/bin/env python3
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
Odometry from the wheels, put right by the LiDAR.

A vacuum touches things all the time, and then its wheels slip: they turn while
the robot stays where it is. In furnished flats the encoders are off by 20 m and
several whole turns after a quarter of an hour, and AMCL loses the robot. This
node compares each scan with one it kept from a moment ago and takes back what
the wheels slipped (scan_odometry.py), so odom holds in contact as well.

  sub  wheel_odom  nav_msgs/Odometry      (the pose; the twist is passed on)
  sub  scan        sensor_msgs/LaserScan  (the stamp is that of the first beam)
  tf   base_frame -> frame of the scan    (once: where the LiDAR sits)
  pub  odom        nav_msgs/Odometry      (at the rate of the wheels)
  tf   odom_frame -> base_frame

Without scans it says what the wheels say.
"""

import math

from geometry_msgs.msg import TransformStamped

from nav_msgs.msg import Odometry

import numpy as np

from oomwoo_localization.scan_odometry import ScanOdometry

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time

from sensor_msgs.msg import LaserScan

from tf2_ros import Buffer, TransformBroadcaster, TransformException, TransformListener


def _seconds(stamp) -> float:
    return stamp.sec + stamp.nanosec * 1e-9


def _heading(q) -> float:
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


class ScanOdometryNode(Node):

    def __init__(self) -> None:
        super().__init__('scan_odometry')
        self.odom_frame = self.declare_parameter('odom_frame', 'odom').value
        self.base_frame = self.declare_parameter('base_frame', 'base_footprint').value
        self.odometry = ScanOdometry()
        self.scan = None            # the last scan, until the wheels are past its end
        self.lidar = None           # its place on the robot: x, y, heading

        self.pub = self.create_publisher(Odometry, 'odom', 20)
        self.tf = TransformBroadcaster(self)
        self.buffer = Buffer()
        self.listener = TransformListener(self.buffer, self)
        # best effort, as drivers send it: a reliable subscription would get nothing
        self.create_subscription(
            Odometry, 'wheel_odom', self._on_wheels, qos_profile_sensor_data)
        self.create_subscription(LaserScan, 'scan', self._on_scan, qos_profile_sensor_data)

    def _on_scan(self, msg: LaserScan) -> None:
        if self.lidar is None:
            try:
                t = self.buffer.lookup_transform(
                    self.base_frame, msg.header.frame_id, Time()).transform
            except TransformException as e:
                self.get_logger().warn('where is the LiDAR? %s' % e, throttle_duration_sec=5.0)
                return
            self.lidar = t.translation.x, t.translation.y, _heading(t.rotation)
        self.scan = msg

    def _compare(self, msg: LaserScan) -> None:
        ranges = np.array(msg.ranges, float)
        hit = np.isfinite(ranges) & (ranges > msg.range_min) & (ranges < msg.range_max)
        i = np.flatnonzero(hit)
        self.odometry.on_scan(
            _seconds(msg.header.stamp), ranges[i], msg.angle_min + i * msg.angle_increment,
            self.lidar, i * msg.time_increment if msg.time_increment > 0.0 else None)

    def _on_wheels(self, msg: Odometry) -> None:
        p, t = msg.pose.pose.position, _seconds(msg.header.stamp)
        self.odometry.on_wheels(t, p.x, p.y, _heading(msg.pose.pose.orientation))
        if self.scan is not None:
            took = (len(self.scan.ranges) - 1) * self.scan.time_increment
            if _seconds(self.scan.header.stamp) + took <= t:
                scan, self.scan = self.scan, None
                self._compare(scan)
        self._publish(msg)

    def _publish(self, wheels: Odometry) -> None:
        x, y, heading = (float(v) for v in self.odometry.pose)
        t = TransformStamped()
        t.header.stamp = wheels.header.stamp
        t.header.frame_id, t.child_frame_id = self.odom_frame, self.base_frame
        t.transform.translation.x, t.transform.translation.y = x, y
        t.transform.rotation.z = math.sin(heading / 2.0)
        t.transform.rotation.w = math.cos(heading / 2.0)
        self.tf.sendTransform(t)
        msg = Odometry(header=t.header, child_frame_id=self.base_frame, twist=wheels.twist)
        msg.pose.pose.position.x, msg.pose.pose.position.y = x, y
        msg.pose.pose.orientation = t.transform.rotation
        msg.pose.covariance = wheels.pose.covariance
        self.pub.publish(msg)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = ScanOdometryNode()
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
