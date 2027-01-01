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
Run one whole dock cycle in dock_cycle.launch.py and judge it.

Sends ~/start to a robot in its dock and watches /dock_cycle/status. The run
passes if the robot had to charge at least once on the way, finished the floor
with the target coverage, and is back in the dock. It ends there, in an error
state, or at max_sim_time_s (or max_wall_time_s, if the simulation stands still).

Prints a line DOCK_SUMMARY and exits 0 (pass), 1 (fail) or 2 (never started).
"""

import json
import sys
import time

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import QoSDurabilityPolicy, QoSProfile

from std_msgs.msg import Float32, String

from std_srvs.srv import Trigger


class DockRunner(Node):

    def __init__(self) -> None:
        super().__init__('dock_regression_runner')
        self.declare_parameter('coverage_target', 0.90)
        self.declare_parameter('max_sim_time_s', 3600.0)
        self.declare_parameter('max_wall_time_s', 7200.0)
        self.declare_parameter('report_path', '/root/dock_report.json')
        self.coverage = 0.0
        self.now = {'state': '', 'reason_code': ''}
        self.seen = []                  # every (state, reason_code) since the start
        latched = QoSProfile(
            depth=1, durability=QoSDurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(
            String, '/dock_cycle/status', self._on_status, latched)
        self.create_subscription(Float32, '/coverage_meter/ratio', self._on_ratio, 10)
        self.starter = self.create_client(Trigger, '/dock_cycle/start')

    def _on_status(self, msg: String) -> None:
        self.now = json.loads(msg.data)
        at = (self.now['state'], self.now['reason_code'])
        if not self.seen or self.seen[-1] != at:
            self.seen.append(at)
            self.get_logger().info('%s %s, coverage %.1f %%' % (*at, 100.0 * self.coverage))

    def _on_ratio(self, msg: Float32) -> None:
        self.coverage = msg.data

    def _wait(self, done, sim_s, wall_s) -> bool:
        start, wall = self.get_clock().now(), time.time()
        while rclpy.ok() and time.time() - wall < wall_s and (
                self.get_clock().now() - start).nanoseconds < sim_s * 1e9:
            rclpy.spin_once(self, timeout_sec=0.2)
            if done():
                return True
        return False

    def run(self) -> int:
        ready = self._wait(
            lambda: self.now['state'] == 'docked' and self.coverage > 0.0
            and self.starter.service_is_ready(), 600.0, 600.0)
        self.seen = []
        if ready:
            self.starter.call_async(Trigger.Request())
        if not ready or not self._wait(
                lambda: self.now['state'] == 'cleaning', 120.0, 600.0):
            self.get_logger().error(
                'DOCK_SUMMARY never started: %s' % json.dumps(self.now))
            return 2
        self._wait(
            lambda: self.now['state'] == 'error'
            or self.now['state'] == 'docked' and ('done', 'SWEEP_COMPLETE') in self.seen,
            self.get_parameter('max_sim_time_s').value,
            self.get_parameter('max_wall_time_s').value)
        result = {
            'end_state': self.now['state'], 'end_reason': self.now['reason_code'],
            'charges': self.seen.count(('docked', 'CHARGING_TO_RESUME')),
            'failed_tries': sum(state == 'returning' and reason in (
                'DOCK_UNREACHABLE', 'DOCK_NOT_FOUND', 'NO_CHARGE')
                for state, reason in self.seen),
            'coverage': round(self.coverage, 4)}
        result['pass'] = (
            result['end_state'] == 'docked' and result['charges'] > 0
            and result['coverage'] >= self.get_parameter('coverage_target').value)
        try:
            with open(self.get_parameter('report_path').value, 'w') as f:
                json.dump(result, f, indent=2)
        except OSError as e:
            self.get_logger().warn(f'could not write report: {e}')
        self.get_logger().info(
            'DOCK_SUMMARY ' + ' '.join('%s=%s' % item for item in result.items()))
        return 0 if result['pass'] else 1


def main(args=None) -> None:
    rclpy.init(args=args)
    node = DockRunner()
    code = 1
    try:
        code = node.run()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    sys.exit(code)


if __name__ == '__main__':
    main()
