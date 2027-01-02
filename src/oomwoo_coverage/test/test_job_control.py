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
"""Start, pause, resume and cancel a coverage job against a stand-in for Nav2."""

import json
import threading
import time

from geometry_msgs.msg import PoseWithCovarianceStamped, Twist

from nav2_msgs.action import NavigateToPose

from nav_msgs.msg import OccupancyGrid

from oomwoo_coverage.coverage_planner_node import CoveragePlanner, latched_qos

import pytest

import rclpy
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node

from std_msgs.msg import Bool, Float32, String

from std_srvs.srv import Trigger


class FakeNav2(Node):
    """Drive for ever to every goal it accepts: a goal only ends when cancelled."""

    def __init__(self):
        super().__init__('fake_nav2')
        self.refuse = False
        self.accept_delay = 0.0
        self.stop_delay = 0.0   # drives on for this long after a cancel
        self.closing = False
        self.goals = []         # (x, y) in the order of arrival
        self.running = 0
        self.cancelled = 0
        self.server = ActionServer(
            self, NavigateToPose, 'navigate_to_pose', self._drive,
            goal_callback=self._on_goal,
            cancel_callback=lambda _goal: CancelResponse.ACCEPT,
            callback_group=ReentrantCallbackGroup())

    def _on_goal(self, request):
        at = request.pose.pose.position
        self.goals.append((at.x, at.y))
        time.sleep(self.accept_delay)
        return GoalResponse.REJECT if self.refuse else GoalResponse.ACCEPT

    def _drive(self, handle):
        self.running += 1
        while rclpy.ok() and not (handle.is_cancel_requested or self.closing):
            time.sleep(0.01)
        time.sleep(self.stop_delay)
        self.running -= 1
        self.cancelled += 1
        if self.closing:
            handle.abort()
        else:
            handle.canceled()
        return NavigateToPose.Result()


def room(value):
    """Return a grid of 4 x 4 m with the same value everywhere."""
    grid = OccupancyGrid()
    grid.info.width = grid.info.height = 80
    grid.info.resolution = 0.05
    grid.data = [value] * 6400
    return grid


class FakeMeter(Node):
    """Say that all or none of the floor is covered, ten times a second."""

    def __init__(self, resettable):
        super().__init__('fake_meter')
        self.resettable = resettable    # 'yes', 'no' (no service) or 'refuses'
        self.covered = False
        self.resets = 0
        self.ratio_pub = self.create_publisher(Float32, 'coverage_ratio', 10)
        self.grid_pub = self.create_publisher(
            OccupancyGrid, 'covered_grid', latched_qos())
        self.create_timer(0.1, self.report)
        if resettable != 'no':
            self.create_service(Trigger, 'reset_coverage', self._on_reset,
                                callback_group=ReentrantCallbackGroup())

    def report(self):
        self.ratio_pub.publish(Float32(data=float(self.covered)))
        self.grid_pub.publish(room(100 if self.covered else 0))

    def _on_reset(self, _request, response):
        time.sleep(0.5)                 # and goes on reporting the old job
        response.success = self.resettable == 'yes'
        if response.success:
            self.covered = False
            self.report()
            self.resets += 1
        return response


class Bench:
    """The planner on a 4 x 4 m room, the stand-in, and what the planner says."""

    def __init__(self, *parameters, meter=None):
        args = [a for p in parameters for a in ('-p', f'coverage_planner:{p}')]
        # a domain of its own: colcon tests the packages in parallel
        rclpy.init(args=['--ros-args', *args] if args else None, domain_id=91)
        self.nav2 = FakeNav2()
        self.planner = CoveragePlanner()
        self.node = Node('bench')
        self.meter = meter and FakeMeter(resettable=meter)
        self.nodes = [n for n in (self.nav2, self.planner, self.node, self.meter) if n]
        self.twists, self.active, self.status = [], [], []
        self.node.create_subscription(
            Twist, 'cmd_vel',
            lambda m: self.twists.append((m.linear.x, m.angular.z)), 50)
        self.node.create_subscription(
            Bool, '/coverage_planner/cleaning_active',
            lambda m: self.active.append(m.data), latched_qos())
        self.node.create_subscription(
            String, '/coverage_planner/status',
            lambda m: self.status.append(json.loads(m.data)), latched_qos())
        self.executor = MultiThreadedExecutor(num_threads=8)
        for node in self.nodes:
            self.executor.add_node(node)
        self.thread = threading.Thread(target=self.executor.spin, daemon=True)
        self.thread.start()

        self.map_pub = self.node.create_publisher(OccupancyGrid, 'map', latched_qos())
        self.map_pub.publish(room(0))
        self.pose_pub = self.node.create_publisher(
            PoseWithCovarianceStamped, 'amcl_pose', latched_qos())
        self.be_at(2.0, 2.0)

    def be_at(self, x, y):
        pose = PoseWithCovarianceStamped()
        pose.pose.pose.position.x, pose.pose.pose.position.y = x, y
        pose.pose.pose.orientation.w = 1.0
        self.pose_pub.publish(pose)

    def call(self, name):
        client = self.node.create_client(Trigger, f'/coverage_planner/{name}')
        assert client.wait_for_service(timeout_sec=5.0)
        future = client.call_async(Trigger.Request())
        assert self.wait(future.done)
        return future.result().success

    @staticmethod
    def wait(condition, timeout=8.0):
        end = time.time() + timeout
        while time.time() < end:
            if condition():
                return True
            time.sleep(0.02)
        return False

    def state(self):
        return self.status[-1]['state'] if self.status else None

    def close(self):
        self.nav2.closing = True
        time.sleep(0.1)
        self.executor.shutdown(timeout_sec=2.0)
        for node in self.nodes:
            node.destroy_node()
        rclpy.shutdown()
        self.thread.join(timeout=5.0)


@pytest.fixture
def bench():
    made = []

    def make(*parameters, **options):
        made.append(Bench(*parameters, **options))
        return made[-1]
    yield make
    for b in made:
        b.close()


def test_pause_cancels_the_goal_and_resume_sends_it_again(bench):
    b = bench('max_retries:=1')     # a goal that fails once is given up
    assert b.wait(lambda: b.nav2.running == 1)
    assert b.wait(lambda: b.state() == 'cleaning') and b.active[-1] is True
    assert not b.call('resume')                 # nothing to resume
    assert b.call('pause') and not b.call('pause')
    assert b.wait(lambda: b.nav2.running == 0 and b.state() == 'paused')
    assert b.active[-1] is False and b.twists[-1] == (0.0, 0.0)
    assert b.status[-1]['recoverable'] is True
    time.sleep(0.7)                             # it stays paused
    assert len(b.nav2.goals) == 1 and b.planner.wp_index == 0
    assert b.call('resume')
    assert b.wait(lambda: b.nav2.running == 1 and b.state() == 'cleaning')
    assert b.nav2.goals == [b.nav2.goals[0]] * 2 and b.active[-1] is True


def test_pause_before_nav2_has_answered(bench):
    b = bench()
    assert b.wait(lambda: b.nav2.running == 1)
    assert b.call('pause') and b.wait(lambda: b.nav2.running == 0)
    b.nav2.accept_delay = 0.5
    # Nav2 accepts the goal after the pause: it must not drive there
    assert b.call('resume') and b.wait(lambda: len(b.nav2.goals) == 2)
    assert b.call('pause')
    assert b.wait(lambda: b.nav2.cancelled == 2)
    time.sleep(0.3)
    assert b.nav2.running == 0 and not b.planner.awaiting
    # resumed before that answer: only the newest goal is left driving
    assert b.call('resume') and b.wait(lambda: len(b.nav2.goals) == 3)
    assert b.call('pause') and b.call('resume')
    assert b.wait(lambda: len(b.nav2.goals) == 4 and b.nav2.cancelled == 3)
    assert b.wait(lambda: b.nav2.running == 1)
    time.sleep(0.3)
    assert b.nav2.running == 1 and b.planner.awaiting and b.planner.wp_index == 0


def test_paused_means_that_nav2_has_stopped(bench):
    b = bench()
    assert b.wait(lambda: b.nav2.running == 1 and b.state() == 'cleaning')
    b.nav2.stop_delay = 1.5
    assert b.call('pause')
    assert b.wait(lambda: b.state() == 'stopping', 0.4) and b.nav2.running == 1
    assert b.status[-1]['reason_code'] == 'PAUSE_REQUESTED'
    assert b.wait(lambda: b.state() == 'paused') and b.nav2.running == 0
    # the same when Nav2 has not even accepted the goal yet
    b.nav2.accept_delay = 0.5
    assert b.call('resume') and b.wait(lambda: len(b.nav2.goals) == 2)
    assert b.call('pause') and b.wait(lambda: b.state() == 'stopping', 0.4)
    assert b.wait(lambda: b.state() == 'paused')
    assert b.nav2.cancelled == 2 and b.nav2.running == 0
    # a goal that Nav2 has refused is not open
    b.nav2.accept_delay, b.nav2.refuse = 0.0, True
    assert b.call('resume') and b.wait(lambda: len(b.nav2.goals) > 3)
    assert b.call('pause') and b.wait(lambda: b.state() == 'paused')
    # and a cancelled job is over only then; an answer that never came (Nav2
    # was restarted) does not count once a later goal is over
    b.nav2.refuse = False
    b.planner.goals_open.add(0)
    assert b.call('resume') and b.wait(lambda: b.nav2.running == 1)
    assert b.call('cancel') and b.wait(lambda: b.state() == 'stopping', 0.4)
    assert b.status[-1]['reason_code'] == 'CANCEL_REQUESTED'
    assert b.wait(lambda: b.state() == 'cancelled') and b.nav2.running == 0


def test_pause_stops_the_reactive_drive(bench):
    b = bench('executor:=reactive')
    assert b.wait(lambda: b.planner.goal_handle)    # the way to the first row
    first = b.nav2.goals[0]
    b.planner.goal_handle.cancel_goal_async()
    b.be_at(first[0] + 0.3, first[1])           # near it: the planner drives itself
    assert b.wait(lambda: any(t != (0.0, 0.0) for t in b.twists))
    assert b.call('pause')
    time.sleep(0.3)
    count = len(b.twists)
    assert b.twists[-1] == (0.0, 0.0)
    time.sleep(0.5)
    assert len(b.twists) == count               # and leaves cmd_vel to others
    assert b.call('resume')
    assert b.wait(lambda: len(b.twists) > count and b.twists[-1] != (0.0, 0.0))


def test_cancel_ends_the_job(bench):
    b = bench()
    assert b.wait(lambda: b.nav2.running == 1)
    assert b.call('cancel')
    assert b.wait(lambda: b.nav2.running == 0 and b.state() == 'cancelled')
    assert b.active[-1] is False and b.status[-1]['recoverable'] is False
    for name in ('pause', 'resume', 'cancel'):
        assert not b.call(name)
    time.sleep(0.5)
    assert len(b.nav2.goals) == 1


def test_start_after_the_end_begins_a_new_job(bench):
    b = bench('stop_at_target:=true', meter='yes')
    assert b.wait(lambda: b.nav2.running == 1)
    assert not b.call('start')                  # one job at a time
    plan = len(b.planner.cached_poses)
    b.planner.wedge_zones, b.planner.escapes_done = [(0.0, 0.0, 9.0)], 25
    b.meter.covered = True
    assert b.wait(lambda: b.state() == 'done') and b.nav2.running == 0
    # the meter takes its time to forget the last job: until then the floor
    # still looks clean, but that must not end the new one
    assert b.call('start') and not b.call('start')
    assert b.wait(lambda: b.nav2.running == 1 and b.state() == 'cleaning')
    assert b.wait(lambda: b.planner.ratio_seen and b.planner.covered_grid is not None)
    assert b.meter.resets == 1 and b.planner.ext_ratio == 0.0
    assert b.nav2.running == 1 and b.state() == 'cleaning'
    assert len(b.planner.cached_poses) == plan and b.planner.escapes_done == 0
    # it listens to the meter again, and the same goes for a cancelled job
    b.meter.covered = True
    assert b.wait(lambda: b.state() == 'done')
    assert b.call('start') and b.wait(lambda: b.state() == 'cleaning')
    assert b.call('cancel') and b.wait(lambda: b.state() == 'cancelled')
    assert b.call('start') and b.wait(lambda: b.meter.resets == 3)
    assert b.wait(lambda: b.nav2.running == 1 and b.state() == 'cleaning')
    assert b.active[-1] is True


@pytest.mark.parametrize('resettable', ['no', 'refuses'])
def test_next_job_without_a_reset_ignores_the_old_coverage(bench, resettable):
    b = bench(meter=resettable)
    assert b.wait(lambda: b.nav2.running == 1)
    b.meter.covered = True
    assert b.call('cancel') and b.wait(lambda: b.state() == 'cancelled')
    assert b.call('start') and b.wait(lambda: b.nav2.running == 1)
    time.sleep(1.0)
    assert b.state() == 'cleaning' and b.planner.covered_grid is None


def test_autostart_false_waits_for_start(bench):
    b = bench('autostart:=false')
    assert b.wait(lambda: b.status and b.status[-1]['reason_code'] == 'WAITING_FOR_START')
    time.sleep(0.5)
    assert b.nav2.goals == [] and b.active == []
    assert not b.call('pause')                  # or start would not start it
    assert b.call('start') and not b.call('start')
    assert b.wait(lambda: b.nav2.running == 1 and b.state() == 'cleaning')
