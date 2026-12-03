# Copyright 2026 Jayadev Rana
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
"""Unit tests for the boustrophedon planner's grid helpers and reactive tick."""

from types import SimpleNamespace

import numpy as np

from oomwoo_coverage.coverage_planner_node import (
    _approaches_contact,
    _contiguous_runs,
    _decompose_cells,
    _dilate,
    _flood_fill,
    _grid_points,
    _min_dist_to_segment,
    _nearest_true,
    _peel_off_zone,
    _pt_in_zones,
    DEFAULT_TICK_HZ,
    tick_rate_hz,
)


def test_peel_off_zone_is_where_the_robot_is():
    # a transit target 1.5 m past the contact must not become the pocket
    assert _peel_off_zone((-0.85, 1.80, 0.1)[:2], (0.626, 1.769)) == (-0.85, 1.80)


def test_peel_off_zone_falls_back_to_the_target_without_a_pose():
    assert _peel_off_zone(None, (0.626, 1.769)) == (0.626, 1.769)
    assert _peel_off_zone(None, None) is None


def test_pt_in_zones_inside_and_outside():
    zones = [(1.0, 1.0, 0.35), (-2.0, 0.5, 0.5)]
    assert _pt_in_zones(1.1, 0.9, zones)          # inside first pocket
    assert _pt_in_zones(-2.0, 0.5, zones)         # dead centre of second
    assert not _pt_in_zones(1.5, 1.5, zones)      # between, outside both
    assert not _pt_in_zones(0.0, 0.0, [])         # no zones -> never inside


def test_pt_in_zones_boundary_is_inclusive():
    # a point exactly on the radius counts as inside (<=), so a wedge spot
    # can't slip back in on a floating-point tie
    assert _pt_in_zones(0.35, 0.0, [(0.0, 0.0, 0.35)])


def test_contiguous_runs_splits_on_gaps():
    runs = _contiguous_runs(np.array([1, 2, 3, 7, 8, 12]))
    assert [list(r) for r in runs] == [[1, 2, 3], [7, 8], [12]]


def test_contiguous_runs_empty_and_single():
    assert _contiguous_runs(np.array([], dtype=int)) == []
    assert [list(r) for r in _contiguous_runs(np.array([5]))] == [[5]]


def test_dilate_zero_radius_returns_copy():
    mask = np.zeros((5, 5), dtype=bool)
    mask[2, 2] = True
    out = _dilate(mask, 0)
    assert bool(np.array_equal(out, mask))
    out[0, 0] = True
    assert not bool(mask[0, 0]), 'radius-0 dilation must return a copy'


def test_dilate_radius_reaches_manhattan_ball():
    mask = np.zeros((9, 9), dtype=bool)
    mask[4, 4] = True
    out = _dilate(mask, 2)
    assert bool(out[2, 4]) and bool(out[4, 2]) and bool(out[3, 3])
    assert not bool(out[1, 4])


def test_flood_fill_two_chambers_stay_separate():
    mask = np.ones((6, 8), dtype=bool)
    mask[:, 4] = False                       # wall splits the room in two
    left = _flood_fill(mask, (0, 0))
    assert bool(left[5, 3]) and not left[:, 5:].any()


def test_decompose_open_room_is_one_cell():
    free = np.zeros((20, 20), dtype=bool)
    free[1:19, 1:19] = True
    cells = _decompose_cells(free)
    assert len(cells) == 1
    assert len(cells[0]) == 18                  # every interior row present


def test_decompose_sofa_splits_into_four_cells():
    # a central obstacle (the "sofa") must yield: below, left-of, right-of,
    # above — four cells, each with exactly ONE interval per row, so a
    # serpentine can sweep each without transiting around the obstacle
    free = np.zeros((30, 30), dtype=bool)
    free[1:29, 1:29] = True
    free[10:20, 10:20] = False                  # the sofa
    cells = _decompose_cells(free)
    assert len(cells) == 4
    for cell in cells:
        rows = [r for r, _, _ in cell]
        assert len(rows) == len(set(rows)), 'one interval per row per cell'
    total = sum(b - a + 1 for cell in cells for _, a, b in cell)
    assert total == int(free.sum()), 'decomposition must cover all free cells'


def test_decompose_two_obstacles_seven_cells():
    free = np.zeros((40, 40), dtype=bool)
    free[1:39, 1:39] = True
    free[8:14, 5:15] = False
    free[22:30, 20:35] = False
    cells = _decompose_cells(free)
    assert len(cells) == 7
    total = sum(b - a + 1 for cell in cells for _, a, b in cell)
    assert total == int(free.sum())


def test_decompose_no_cell_straddles_the_obstacle():
    free = np.zeros((30, 30), dtype=bool)
    free[1:29, 1:29] = True
    free[10:20, 10:20] = False
    for cell in _decompose_cells(free):
        for r, a, b in cell:
            if 10 <= r < 20:
                assert b < 10 or a >= 20, \
                    'a cell interval must never span the obstacle'


def test_nearest_true_prefers_close_cells():
    mask = np.zeros((10, 10), dtype=bool)
    mask[3, 3] = True
    mask[9, 9] = True
    assert _nearest_true(mask, cx=4, cy=4) == (3, 3)
    assert _nearest_true(np.zeros((4, 4), dtype=bool), 1, 1, max_r=3) is None


class _FakeNav:
    def __init__(self, ready=True):
        self.ready = ready

    def server_is_ready(self):
        return self.ready


def _reactive_stub(dist, live, ready=True, pose='ok', finished=False, advance=True,
                   bumps=()):
    """Build a CoveragePlanner stand-in with just what _tick_reactive touches."""
    from types import MethodType

    from geometry_msgs.msg import PoseStamped
    from oomwoo_coverage.coverage_planner_node import CoveragePlanner

    sent, published = [], []
    target = PoseStamped()
    target.pose.position.x = dist
    me = SimpleNamespace(
        awaiting=False, goal_deadline=None, finished=finished, wp_index=0,
        cached_poses=[target], min_transit_len=1.0, reach_tol=0.12,
        _pass_cmd_live=live, nav_client=_FakeNav(ready),
        cmd_pub=SimpleNamespace(publish=published.append),
        _maybe_wedge_escape=lambda: False,
        _robot_pose=lambda: (0.0, 0.0, 0.0) if pose == 'ok' else None,
        _advance_to_target=lambda: advance,
        _send_goal_to=sent.append,
        bump_pts=np.array(bumps, dtype=float).reshape(-1, 2), bump_clearance=0.20,
        _bump_left_t=None, _bump_right_t=None, bumper_fresh_sec=0.5,
        get_logger=lambda: SimpleNamespace(info=lambda *a, **k: None))
    me._stop_pass_cmd = MethodType(CoveragePlanner._stop_pass_cmd, me)
    me._bumper_fresh = MethodType(CoveragePlanner._bumper_fresh, me)
    return me, MethodType(CoveragePlanner._tick_reactive, me), sent, published


def test_transit_dispatch_zeroes_live_pass_command():
    me, tick, sent, published = _reactive_stub(dist=3.0, live=True)
    tick()
    assert len(sent) == 1
    assert len(published) == 1
    assert published[0].linear.x == 0.0 and published[0].angular.z == 0.0
    assert not me._pass_cmd_live


def test_transit_without_live_command_publishes_nothing():
    _, tick, sent, published = _reactive_stub(dist=3.0, live=False)
    tick()
    assert len(sent) == 1 and published == []


def test_transit_with_server_not_ready_still_zeroes_once():
    me, tick, sent, published = _reactive_stub(dist=3.0, live=True, ready=False)
    tick()
    tick()
    assert sent == [] and len(published) == 1


def test_no_pose_zeroes_live_pass_command():
    _, tick, _, published = _reactive_stub(dist=0.5, live=True, pose=None)
    tick()
    assert len(published) == 1


def test_reached_waypoint_tick_is_silent_and_the_transit_tick_zeroes():
    from geometry_msgs.msg import PoseStamped

    me, tick, sent, published = _reactive_stub(dist=0.05, live=True)
    far = PoseStamped()
    far.pose.position.x = 3.0
    me.cached_poses.append(far)
    tick()      # within reach_tol: only the index moves, the command stands
    assert published == [] and me.wp_index == 1 and me._pass_cmd_live
    tick()      # next target is a transit: zero, then the goal
    assert len(sent) == 1 and len(published) == 1 and not me._pass_cmd_live


def test_coverage_complete_zeroes_but_gapfill_restart_does_not():
    _, tick, _, published = _reactive_stub(
        dist=0.5, live=True, advance=False, finished=True)
    tick()
    assert len(published) == 1
    _, tick, _, published = _reactive_stub(
        dist=0.5, live=True, advance=False, finished=False)
    tick()
    assert published == []


def test_normal_pass_tick_keeps_driving_and_marks_command_live():
    me, tick, _, published = _reactive_stub(dist=0.5, live=False)
    me.v_cruise, me.rotate_speed, me.k_heading, me.align_tol = 0.3, 1.0, 1.5, 0.3
    me.no_progress_sec = 10.0
    me._drive_best_dist = None
    me._drive_progress_t = None
    me._elapsed = lambda t: 0.0
    me.get_clock = lambda: SimpleNamespace(now=lambda: 0)
    tick()
    assert len(published) == 1 and published[0].linear.x == 0.3
    assert me._pass_cmd_live


def test_tick_hz_default_is_20():
    assert DEFAULT_TICK_HZ == 20.0
    assert tick_rate_hz(5.0) == 5.0
    assert 1.0 / tick_rate_hz(DEFAULT_TICK_HZ) == 0.05


def test_tick_rate_hz_accepts_values_in_range():
    assert tick_rate_hz(20.0) == 20.0
    assert tick_rate_hz(20) == 20.0
    assert tick_rate_hz(1.0) == 1.0 and tick_rate_hz(100.0) == 100.0


def test_tick_hz_rejects_unusable_values():
    for bad in (0, 0.0, -5.0, 0.5, 1e-300, 101.0, 1e6, float('nan'),
                float('inf'), None, 'x'):
        assert tick_rate_hz(bad) == DEFAULT_TICK_HZ


def test_min_dist_to_segment():
    pts = np.array([[1.0, 0.5], [3.0, 0.0]])
    assert _min_dist_to_segment(np.zeros((0, 2)), (0, 0), (2, 0)) == float('inf')
    assert abs(_min_dist_to_segment(pts[:1], (0, 0), (2, 0)) - 0.5) < 1e-9
    # past the end of the segment: the distance to its end point
    assert abs(_min_dist_to_segment(pts[1:], (0, 0), (2, 0)) - 1.0) < 1e-9
    # a zero-length segment is a point
    assert abs(_min_dist_to_segment(pts, (1, 0), (1, 0)) - 0.5) < 1e-9


def test_grid_points_are_the_occupied_cell_centres():
    info = SimpleNamespace(width=3, height=2, resolution=0.05, origin=SimpleNamespace(
        position=SimpleNamespace(x=1.0, y=-1.0)))
    msg = SimpleNamespace(info=info, data=[-1, -1, 100, -1, 0, -1])
    pts = _grid_points(msg)
    assert pts.shape == (1, 2)
    assert np.allclose(pts[0], (1.125, -0.975))


def test_pass_into_a_known_contact_goes_to_nav2():
    # a 0.5 m pass is normally driven straight on /cmd_vel; with a contact on
    # its line it goes to Nav2, and the live pass command is zeroed first
    me, tick, sent, published = _reactive_stub(dist=0.5, live=True, bumps=[(0.3, 0.05)])
    tick()
    assert len(sent) == 1
    assert len(published) == 1 and published[0].linear.x == 0.0


def test_pass_clear_of_contacts_is_driven():
    # 0.4 m beside the pass line: farther than bump_clearance, driven as before
    me, tick, sent, published = _reactive_stub(dist=0.5, live=False, bumps=[(0.3, 0.4)])
    me.v_cruise, me.rotate_speed, me.k_heading, me.align_tol = 0.3, 1.0, 1.5, 0.3
    me.no_progress_sec = 10.0
    me._drive_best_dist = None
    me._drive_progress_t = None
    me._elapsed = lambda t: 0.0
    me.get_clock = lambda: SimpleNamespace(now=lambda: 0)
    tick()
    assert sent == []
    assert len(published) == 1 and published[0].linear.x == 0.3


def test_waypoint_near_a_contact_is_skipped():
    from types import MethodType

    from geometry_msgs.msg import PoseStamped
    from oomwoo_coverage.coverage_planner_node import CoveragePlanner

    near, far = PoseStamped(), PoseStamped()
    near.pose.position.x, far.pose.position.x = 0.1, 1.0
    me = SimpleNamespace(cached_poses=[near, far], bump_pts=np.array([[0.0, 0.0]]),
                         bump_clearance=0.15, _covered_at=lambda p: False,
                         _in_wedge_zone=lambda p: False, bump_touched=np.zeros((0, 2)),
                         bump_touched_clearance=0.20)
    me._near_bump = MethodType(CoveragePlanner._near_bump, me)
    skip = MethodType(CoveragePlanner._skip_waypoint, me)
    assert skip(0) and not skip(1)
    # a contact the map explains (not in the costmap) still keeps waypoints off
    me.bump_pts = np.zeros((0, 2))
    me.bump_touched = np.array([[0.95, 0.1]])
    assert not skip(0) and skip(1)


def test_every_contact_in_map_frame_keeps_waypoints_off():
    from types import MethodType

    from oomwoo_coverage.coverage_planner_node import CoveragePlanner

    me = SimpleNamespace(global_frame='map', bump_touched=np.zeros((0, 2)))
    cb = MethodType(CoveragePlanner._on_bump_touched, me)
    info = SimpleNamespace(width=4, height=2, resolution=0.05, origin=SimpleNamespace(
        position=SimpleNamespace(x=0.0, y=0.0)))
    cb(SimpleNamespace(header=SimpleNamespace(frame_id='odom'), info=info,
                       data=[100, -1, -1, -1, -1, -1, -1, -1]))
    assert len(me.bump_touched) == 0                # odom: before localization
    cb(SimpleNamespace(header=SimpleNamespace(frame_id='map'), info=info,
                       data=[100, -1, -1, -1, -1, -1, -1, 100]))
    assert np.allclose(me.bump_touched, [[0.025, 0.025], [0.175, 0.075]])


def test_a_leg_toward_a_contact_approaches_it_one_leaving_it_does_not():
    contact = np.array([[0.3, 0.05]])
    assert _approaches_contact(contact, (0.0, 0.0), (0.5, 0.0), 0.2)
    # starting 0.18 m from a fresh contact and driving away: free to go
    assert not _approaches_contact(np.array([[0.18, 0.0]]), (0.0, 0.0), (-0.5, 0.0), 0.2)
    # passing farther than the clearance
    assert not _approaches_contact(np.array([[0.3, 0.3]]), (0.0, 0.0), (0.5, 0.0), 0.2)
    assert not _approaches_contact(np.zeros((0, 2)), (0.0, 0.0), (0.5, 0.0), 0.2)


def test_handing_a_pass_to_nav2_forgets_its_best_distance():
    # a pass left mid-way must not make the next leg look stuck
    me, tick, sent, _ = _reactive_stub(dist=0.5, live=True, bumps=[(0.3, 0.05)])
    me._drive_best_dist = 0.2
    tick()
    assert len(sent) == 1 and me._drive_best_dist is None


def test_no_handover_while_a_bumper_is_pressed():
    # the held-bumper peel-off owns a fresh contact; the pass is driven as before
    me, tick, sent, published = _reactive_stub(dist=0.5, live=False, bumps=[(0.3, 0.05)])
    me.v_cruise, me.rotate_speed, me.k_heading, me.align_tol = 0.3, 1.0, 1.5, 0.3
    me.no_progress_sec = 10.0
    me._drive_best_dist = None
    me._drive_progress_t = None
    me._elapsed = lambda t: 0.0
    me.get_clock = lambda: SimpleNamespace(now=lambda: 0)
    me._bump_left_t = 0
    tick()
    assert sent == []
    assert len(published) == 1 and published[0].linear.x == 0.3


def _bump_map_stub(frame='map'):
    from types import MethodType

    from oomwoo_coverage.coverage_planner_node import CoveragePlanner

    logs = []
    me = SimpleNamespace(global_frame='map', bump_pts=np.zeros((0, 2)),
                         get_logger=lambda: SimpleNamespace(info=logs.append))
    cb = MethodType(CoveragePlanner._on_bump_map, me)
    grid = SimpleNamespace(
        header=SimpleNamespace(frame_id=frame),
        info=SimpleNamespace(width=20, height=20, resolution=0.05, origin=SimpleNamespace(
            position=SimpleNamespace(x=0.0, y=0.0))),
        data=[0] * 400)
    grid.data[5 * 20 + 12] = 100                  # (0.625, 0.275)
    grid.data[5 * 20 + 13] = 100                  # (0.675, 0.275)
    return me, cb, grid, logs


def test_bump_costmap_cells_are_the_contacts_and_leave_with_them():
    me, cb, grid, logs = _bump_map_stub()
    cb(grid)
    assert me.bump_pts.shape == (2, 2) and np.allclose(me.bump_pts[0], (0.625, 0.275))
    assert logs
    # bump_map forgot them (the robot drove through): the planner does too
    grid.data = [0] * 400
    cb(grid)
    assert len(me.bump_pts) == 0


def test_bump_map_in_another_frame_is_ignored():
    me, cb, grid, _ = _bump_map_stub(frame='odom')
    cb(grid)
    assert len(me.bump_pts) == 0


def test_default_clearance_keeps_the_robot_off_a_costmap_disc():
    from oomwoo_coverage.coverage_planner_node import BUMP_CLEARANCE

    # bump_map's 0.10 m disc on the 0.05 m grid: 13 cells round the contact cell
    pts = np.array([(dx * 0.05, dy * 0.05) for dx in range(-2, 3) for dy in range(-2, 3)
                    if dx * dx + dy * dy <= 4], dtype=float)
    for k in range(72):
        th = np.radians(5 * k)
        p = (0.19 * np.cos(th), 0.19 * np.sin(th))
        # a robot centre 0.19 m from the contact touches it (radius 0.1745): kept off
        assert _min_dist_to_segment(pts, p, p) < BUMP_CLEARANCE
    assert _min_dist_to_segment(pts, (0.24, 0.0), (0.24, 0.0)) > BUMP_CLEARANCE
