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
    _dilate_round,
    _escape_cmd,
    _flood_fill,
    _free_mask,
    _grid_points,
    _meets_contact,
    _min_dist_to_segment,
    _nearest_true,
    _peel_off_zone,
    _pt_in_zones,
    _rejection_warning_due,
    DEFAULT_TICK_HZ,
    tick_rate_hz,
)


def test_peel_off_zone_is_where_the_robot_is():
    # a transit target 1.5 m past the contact must not become the pocket
    assert _peel_off_zone((-0.85, 1.80, 0.1)[:2], (0.626, 1.769)) == (-0.85, 1.80)


def test_peel_off_zone_falls_back_to_the_target_without_a_pose():
    assert _peel_off_zone(None, (0.626, 1.769)) == (0.626, 1.769)
    assert _peel_off_zone(None, None) is None


def test_free_mask_keeps_the_body_out_of_obstacles_and_keepout():
    grid = np.zeros((20, 20), dtype=np.int16)          # all FREE
    grid[0, :] = 100                                   # a wall along row 0
    keepout = np.zeros((20, 20), dtype=bool)
    keepout[10, 10] = True                             # one no-go cell
    free = _free_mask(grid, 3, keepout, 3.6)           # r 0.18 m at 0.05 m
    assert not free[3, 5] and free[4, 5]               # 3 cells off the wall
    assert not free[10, 10] and not free[10, 14] and not free[6, 10]
    assert free[10, 15] and free[5, 10]                # just past the radius
    assert _free_mask(grid, 3)[10, 10]                 # no mask, no no-go


def test_keepout_disk_covers_the_diagonal():
    # a 4-neighbour (diamond) growth would leave (12, 13) free; its centre is
    # 0.125 x 0.075 m from the no-go cell's edge, 0.146 m < r 0.18 m
    keepout = np.zeros((20, 20), dtype=bool)
    keepout[10, 10] = True
    free = _free_mask(np.zeros((20, 20), dtype=np.int16), 1, keepout, 3.6)
    assert not free[12, 13] and not free[13, 12]
    assert free[13, 14]                                # 0.175 x 0.125 m: clear


def test_keepout_disk_on_a_grid_smaller_than_the_disk():
    keepout = np.zeros((3, 4), dtype=bool)
    keepout[1, 1] = True
    free = _free_mask(np.zeros((3, 4), dtype=np.int16), 0, keepout, 3.6)
    assert not free.any()


def test_free_mask_without_keepout_is_unchanged():
    grid = np.zeros((10, 10), dtype=np.int16)
    grid[5, 5] = -1                                    # unknown counts as blocked
    free = _free_mask(grid, 2)
    assert not free[5, 5] and not free[5, 7] and free[5, 8]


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


def test_dilate_round_grows_a_disc_not_a_diamond():
    mask = np.zeros((9, 9), dtype=bool)
    mask[4, 4] = True
    out = _dilate_round(mask, 3)
    assert out[4, 7] and out[7, 4]                  # on the axes
    assert out[6, 6] and not out[7, 7]              # 8 <= 9 in, 18 > 9 out
    assert out[5, 6] and not out[5, 7]              # (1, 2): 5 in, (1, 3): 10 out
    assert _dilate_round(mask, 0).sum() == 1
    assert _dilate_round(mask, 20).all()            # larger than the grid is fine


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
        bumper_reflex=True,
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


def _pass_stub(bump_left=None, bump_right=None, reflex=True, target_y=0.0):
    me, tick, _, published = _reactive_stub(dist=0.5, live=False)
    me.v_cruise, me.rotate_speed, me.k_heading, me.align_tol = 0.3, 1.0, 1.5, 0.3
    me.no_progress_sec = 10.0
    me._drive_best_dist = None
    me._drive_progress_t = None
    me._elapsed = lambda t: 0.0
    me.get_clock = lambda: SimpleNamespace(now=lambda: 0)
    me.bumper_reflex = reflex
    me._bump_left_t, me._bump_right_t = bump_left, bump_right
    me.cached_poses[0].pose.position.y = target_y
    me._bumper_fresh = lambda t: t is not None
    return me, tick, published


def test_normal_pass_tick_keeps_driving_and_marks_command_live():
    me, tick, published = _pass_stub()
    tick()
    assert len(published) == 1 and published[0].linear.x == 0.3
    assert me._pass_cmd_live


def test_bumper_reflex_stops_driving_into_a_contact():
    for bumps in ({'bump_left': 1.0}, {'bump_right': 1.0}):
        me, tick, published = _pass_stub(**bumps)
        tick()
        assert len(published) == 1
        assert published[0].linear.x == 0.0 and published[0].angular.z == 0.0
        assert not me._pass_cmd_live
    _, tick, published = _pass_stub(bump_left=1.0, reflex=False)
    tick()
    assert published[0].linear.x == 0.3


def test_bumper_reflex_still_turns_toward_the_target():
    # target 0.2 rad off the heading, inside align_tol: cruise, steer 1.5 * 0.2
    y = 0.5 * np.tan(0.2)
    _, tick, published = _pass_stub(target_y=y)
    tick()
    assert published[0].linear.x == 0.3
    assert abs(published[0].angular.z - 0.3) < 1e-9
    me, tick, published = _pass_stub(bump_left=1.0, target_y=y)
    tick()
    assert published[0].linear.x == 0.0
    assert abs(published[0].angular.z - 0.3) < 1e-9
    assert me._pass_cmd_live


def test_no_progress_skip_still_fires_under_the_bumper_reflex():
    me, tick, published = _pass_stub(bump_left=1.0)
    me._drive_best_dist, me._drive_progress_t = 0.5, 0.0
    me._elapsed = lambda t: me.no_progress_sec
    me.consecutive_skips = 0
    me.get_logger = lambda: SimpleNamespace(warn=lambda msg: None)
    tick()
    assert published == [] and me.wp_index == 1 and me.consecutive_skips == 1


def _escape_tick_stub(t_since_start, turn_in_place=True, bumps=()):
    """Build a stand-in for _tick with an escape that started t_since_start s ago."""
    from types import MethodType

    from oomwoo_coverage.coverage_planner_node import CoveragePlanner
    from rclpy.duration import Duration
    from rclpy.time import Time

    published = []
    start = Time(seconds=100.0)
    me = SimpleNamespace(
        map_msg=object(), total_free_cells=1, ext_ratio=0.0,
        _warn_if_no_feedback=lambda: None, stop_at_target=False,
        finished=False, paused=False, start_wanted=True,
        plan_started=True, _pass_cmd_live=True,
        escape_sec=2.5, escape_speed=-0.12, _escape_az=0.6,
        escape_turn_in_place=turn_in_place,
        escape_until=start + Duration(seconds=2.5),
        bump_stop_sec=0.6, bump_stop_radius=0.12, _robot_pose=lambda: (0.0, 0.0, 0.0),
        bump_pts=np.array(bumps, dtype=float).reshape(-1, 2),
        cmd_pub=SimpleNamespace(publish=published.append),
        get_clock=lambda: SimpleNamespace(
            now=lambda: start + Duration(seconds=t_since_start)))
    me._backs_into_contact = MethodType(CoveragePlanner._backs_into_contact, me)
    return me, MethodType(CoveragePlanner._step, me), published


def test_escape_tick_backs_out_then_turns_then_stops():
    for t, want in ((0.05, (-0.12, 0.0)), (1.3, (0.0, 0.6)), (2.6, (0.0, 0.0))):
        me, tick, published = _escape_tick_stub(t)
        tick()
        assert len(published) == 1
        assert (published[0].linear.x, published[0].angular.z) == want
    assert me.escape_until is None and not me._pass_cmd_live
    me, tick, published = _escape_tick_stub(1.3, turn_in_place=False)
    tick()
    assert (published[0].linear.x, published[0].angular.z) == (-0.12, 0.6)


def test_escape_does_not_back_onto_a_known_contact():
    for contact, v in (((-0.18, 0.0), 0.0), ((0.18, 0.0), -0.12), ((-0.05, 0.0), -0.12)):
        _, tick, published = _escape_tick_stub(0.5, bumps=[contact])
        tick()
        # the last one lies under the robot already: backing out leaves it
        assert published[0].linear.x == v, contact


def test_escape_backs_straight_out_then_turns_in_place():
    assert _escape_cmd(0.0, 2.5, -0.12, 0.6) == (-0.12, 0.0)
    assert _escape_cmd(1.2, 2.5, -0.12, 0.6) == (-0.12, 0.0)
    assert _escape_cmd(1.25, 2.5, -0.12, 0.6) == (0.0, 0.6)
    assert _escape_cmd(2.4, 2.5, -0.12, -0.6) == (0.0, -0.6)
    # no bumper side known: the whole escape is a straight reverse
    assert _escape_cmd(2.0, 2.5, -0.12, 0.0) == (-0.12, 0.0)
    # escape_turn_in_place:=False keeps the arc
    assert _escape_cmd(0.5, 2.5, -0.12, 0.6, turn_in_place=False) == (-0.12, 0.6)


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


def test_rejection_warning_waits_out_a_normal_bring_up():
    # healthy bring-ups rejected goals for up to about 5 s
    assert not _rejection_warning_due(5.0, None)
    assert not _rejection_warning_due(14.9, None)
    assert _rejection_warning_due(15.0, None)
    assert not _rejection_warning_due(80.0, 59.0)
    assert _rejection_warning_due(80.0, 60.0)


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
                         _in_wedge_zone=lambda p: False)
    me._near_bump = MethodType(CoveragePlanner._near_bump, me)
    skip = MethodType(CoveragePlanner._skip_waypoint, me)
    assert skip(0) and not skip(1)


def test_a_leg_toward_a_contact_approaches_it_one_leaving_it_does_not():
    contact = np.array([[0.3, 0.05]])
    assert _approaches_contact(contact, (0.0, 0.0), (0.5, 0.0), 0.2)
    # starting 0.18 m from a fresh contact and driving away: free to go
    assert not _approaches_contact(np.array([[0.18, 0.0]]), (0.0, 0.0), (-0.5, 0.0), 0.2)
    # passing farther than the clearance
    assert not _approaches_contact(np.array([[0.3, 0.3]]), (0.0, 0.0), (0.5, 0.0), 0.2)
    assert not _approaches_contact(np.zeros((0, 2)), (0.0, 0.0), (0.5, 0.0), 0.2)


def test_handing_a_pass_to_nav2_for_a_contact_forgets_its_best_distance():
    # a pass left mid-way must not make the next leg look stuck
    me, tick, sent, _ = _reactive_stub(dist=0.5, live=True, bumps=[(0.3, 0.05)])
    me._drive_best_dist = 0.2
    tick()
    assert len(sent) == 1 and me._drive_best_dist is None


def test_a_long_transit_without_contacts_keeps_its_best_distance():
    # as upstream: only a contact hand-over resets the best distance
    me, tick, sent, _ = _reactive_stub(dist=3.0, live=True)
    me._drive_best_dist = 0.2
    tick()
    assert len(sent) == 1 and me._drive_best_dist == 0.2


def test_no_handover_while_a_bumper_is_pressed():
    # the held-bumper peel-off owns a fresh contact; the pass is driven as before
    me, tick, sent, published = _reactive_stub(dist=0.5, live=False, bumps=[(0.3, 0.05)])
    me.bumper_reflex = False        # would hold the robot still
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


def test_meets_contact_follows_the_arc():
    pose = (1.0, 1.0, np.pi / 2)            # looks along +y
    for contact, v, w, meets in (((1.05, 1.18), 0.2, 0.0, True),
                                 ((1.05, 0.82), 0.2, 0.0, False),   # behind
                                 ((1.05, 0.82), -0.1, 0.0, True),
                                 ((1.15, 1.05), 0.2, 0.0, False),   # beside
                                 ((1.00, 1.25), 0.2, 0.0, False),   # farther
                                 ((0.88, 1.17), 0.1, 0.0, False),   # just outside
                                 ((0.88, 1.17), 0.1, 0.8, True),    # turns into it
                                 ((1.05, 1.18), 0.0, 0.8, False)):  # turns in place
        assert _meets_contact(np.array([contact]), pose, v, w, 0.12) == meets, contact
    # the robot stands on it already: driving on leaves it
    assert not _meets_contact(np.array([[1.0, 1.0]]), pose, 0.2, 0.0, 0.12)
    assert not _meets_contact(np.zeros((0, 2)), pose, 0.2, 0.0, 0.12)


def _goal_stub(goal_x, bumps, v=0.2, age=0.1):
    """Build a CoveragePlanner stand-in with a Nav2 goal at (goal_x, 0) in flight."""
    from types import MethodType

    from geometry_msgs.msg import PoseStamped
    from oomwoo_coverage.coverage_planner_node import CoveragePlanner
    from rclpy.time import Time

    goal, halts = PoseStamped(), []
    goal.pose.position.x = goal_x
    me = SimpleNamespace(
        bump_stop_sec=0.6, bump_stop_radius=0.12,
        bump_pts=np.array(bumps, dtype=float).reshape(-1, 2),
        bump_clearance=0.20, cached_poses=[goal], wp_index=0, consecutive_skips=0,
        _cmd=(v, 0.0), _cmd_t=0, _stops=(0.0, 0.0, None, 0), hold_until=None,
        back_until=None,
        _elapsed=lambda t: age, _robot_pose=lambda: (0.0, 0.0, 0.0),
        _halt=lambda: halts.append(1),
        get_clock=lambda: SimpleNamespace(now=lambda: Time(seconds=5)),
        get_logger=lambda: SimpleNamespace(info=lambda *a, **k: None))
    me._near_bump = MethodType(CoveragePlanner._near_bump, me)
    return me, MethodType(CoveragePlanner._stop_at_contact, me), halts


def test_a_goal_that_drives_into_a_new_contact_is_dropped():
    me, stop, halts = _goal_stub(1.0, [(0.18, 0.05)])
    assert stop() and halts == [1]
    assert me.back_until.nanoseconds == int(5.6e9)
    assert me.hold_until.nanoseconds == int(6.1e9)
    assert me.wp_index == 0                 # tried again, Nav2 may know a way round


def test_after_three_stops_in_one_place_nav2_may_go_on():
    me, stop, halts = _goal_stub(1.0, [(0.18, 0.05)])
    for until in (5.6, 6.2, 6.8):           # backs off farther every time
        assert stop() and abs(me.back_until.nanoseconds * 1e-9 - until) < 1e-3
    assert not stop() and len(halts) == 3
    assert (me.wp_index, me.consecutive_skips) == (0, 0)
    me._robot_pose = lambda: (0.0, -0.4, 0.0)       # somewhere else
    me.bump_pts = me.bump_pts - (0.0, 0.4)
    assert stop() and me._stops[3] == 1


def test_no_stop_when_the_contact_is_not_in_the_way():
    # beside the robot, farther than the clearance, turning in place, old command, none
    for bumps, v, age in (([(0.05, 0.16)], 0.2, 0.1), ([(0.3, 0.0)], 0.2, 0.1),
                          ([(0.18, 0.05)], 0.0, 0.1), ([(0.18, 0.05)], 0.2, 0.6), ([], 0.2, 0.1)):
        _, stop, halts = _goal_stub(1.0, bumps, v, age)
        assert not stop() and halts == []


def test_a_goal_that_lies_at_a_new_contact_is_dropped():
    me, stop, halts = _goal_stub(1.0, [(1.1, 0.0)], v=0.0)
    assert stop() and halts == [1] and me.back_until is None
    assert me.consecutive_skips == 0        # _advance_to_target skips the waypoint


def _bump_map_stub(frame='map'):
    from types import MethodType

    from oomwoo_coverage.coverage_planner_node import CoveragePlanner

    info = SimpleNamespace(width=20, height=20, resolution=0.05, origin=SimpleNamespace(
        position=SimpleNamespace(x=0.0, y=0.0)))
    explained = np.zeros((20, 20), dtype=bool)
    explained[:, :4] = True                       # a wall at x < 0.2 m, grown
    logs = []
    me = SimpleNamespace(
        global_frame='map', map_msg=SimpleNamespace(info=info), explained=explained,
        bump_pts=np.zeros((0, 2)), _bump_raw=np.zeros((0, 2)),
        get_logger=lambda: SimpleNamespace(info=logs.append))
    me._unexplained = MethodType(CoveragePlanner._unexplained, me)
    cb = MethodType(CoveragePlanner._on_bump_map, me)
    grid = SimpleNamespace(
        header=SimpleNamespace(frame_id=frame),
        info=SimpleNamespace(width=20, height=20, resolution=0.05, origin=SimpleNamespace(
            position=SimpleNamespace(x=0.0, y=0.0))),
        data=[-1] * 400)
    grid.data[5 * 20 + 2] = 100                   # (0.125, 0.275): on the wall's margin
    grid.data[5 * 20 + 12] = 100                  # (0.625, 0.275): in the open
    return me, cb, grid, logs


def test_bump_map_keeps_only_contacts_the_map_does_not_explain():
    me, cb, grid, logs = _bump_map_stub()
    cb(grid)
    assert len(me._bump_raw) == 2
    assert me.bump_pts.shape == (1, 2) and np.allclose(me.bump_pts[0], (0.625, 0.275))
    assert logs


def test_bump_map_in_another_frame_is_ignored():
    me, cb, grid, _ = _bump_map_stub(frame='odom')
    cb(grid)
    assert len(me.bump_pts) == 0


def test_build_masks_marks_the_cells_next_to_the_map_as_explained():
    # the real _build_masks builds the mask that _unexplained reads
    from types import MethodType

    from nav_msgs.msg import OccupancyGrid
    from oomwoo_coverage.coverage_planner_node import CoveragePlanner

    m = OccupancyGrid()
    m.info.width, m.info.height, m.info.resolution = 20, 20, 0.05
    m.info.origin.orientation.w = 1.0
    data = np.zeros((20, 20), dtype=np.int8)
    data[:, 0] = 100                              # a wall at x < 0.05 m
    m.data = data.flatten().tolist()
    me = SimpleNamespace(map_msg=m, robot_radius=0.1, keepout=None, use_bump_map=True,
                         bump_map_margin=0.10, explained=None)
    MethodType(CoveragePlanner._build_masks, me)()
    assert me.explained.shape == (20, 20)
    assert me.explained[10, 2] and not me.explained[10, 3]     # two cells of margin
    me._unexplained = MethodType(CoveragePlanner._unexplained, me)
    pts = np.array([[0.125, 0.5], [0.625, 0.5]])  # on the margin, in the open
    kept = me._unexplained(pts)
    assert kept.shape == (1, 2) and np.allclose(kept[0], (0.625, 0.5))
    me.use_bump_map = False
    me.explained = None
    MethodType(CoveragePlanner._build_masks, me)()
    assert me.explained is None                   # flag off: nothing extra is built


def test_bump_map_is_forgotten_when_nothing_is_reachable():
    from types import MethodType

    from oomwoo_coverage.coverage_planner_node import CoveragePlanner
    from rclpy.time import Time

    calls = []
    me = SimpleNamespace(
        awaiting=False, consecutive_skips=0, escape_after=2, wedges_in_a_row=0,
        use_bump_map=True, bump_forget_after=3, bump_pts=np.ones((2, 2)),
        _bump_raw=np.ones((4, 2)), cached_poses=[], wp_index=0, wedge_zones=[],
        escapes_done=0, max_escapes=100, escape_sec=2.5, escape_turn_in_place=True,
        _escape_angular=lambda: 0.0,
        get_clock=lambda: SimpleNamespace(now=lambda: Time(seconds=5.0)),
        get_logger=lambda: SimpleNamespace(warn=lambda *a, **k: None),
        forget_client=SimpleNamespace(
            service_is_ready=lambda: True, call_async=calls.append))
    me._forget_bumps = MethodType(CoveragePlanner._forget_bumps, me)
    wedge = MethodType(CoveragePlanner._maybe_wedge_escape, me)

    def skip_two():
        me.consecutive_skips = 2
        assert wedge()
    skip_two()
    skip_two()
    me.wedges_in_a_row = 0              # a waypoint was reached in between
    skip_two()
    skip_two()
    assert calls == [] and len(me.bump_pts) == 2
    skip_two()
    assert len(calls) == 1 and len(me.bump_pts) == 0 and len(me._bump_raw) == 0
    for _ in range(3):                  # nothing left to forget
        skip_two()
    assert len(calls) == 1
