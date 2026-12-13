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

"""Launch graph checks for coverage_regression covered_source (no Gazebo)."""
import importlib.util
from pathlib import Path
import unittest

try:
    from launch import LaunchContext
    from launch.actions import OpaqueFunction
except ImportError:
    LaunchContext = None

LAUNCH_PKGS = ('oomwoo_gazebo', 'oomwoo_one', 'ros_gz_sim', 'nav2_bt_navigator')


def _missing_packages():
    try:
        from ament_index_python.packages import (
            get_package_share_directory, PackageNotFoundError)
    except ImportError:
        return list(LAUNCH_PKGS)
    missing = []
    for name in LAUNCH_PKGS + ('oomwoo_coverage',):
        try:
            get_package_share_directory(name)
        except PackageNotFoundError:
            missing.append(name)
    return missing


MISSING = _missing_packages() if LaunchContext is not None else []


def _text(subs, ctx):
    return ''.join(sub if isinstance(sub, str) else sub.perform(ctx)
                   for sub in subs)


def _remaps(node, ctx):
    # launch_ros keeps the rules private until the node is executed
    return {_text(src, ctx): _text(dst, ctx)
            for src, dst in node._Node__remappings}


@unittest.skipIf(LaunchContext is None, 'ROS2 Jazzy launch is unavailable')
@unittest.skipIf(bool(MISSING), f'launch packages not installed: {MISSING}')
class CoveredSourceLaunchTests(unittest.TestCase):
    def setUp(self):
        pkg = Path(__file__).resolve().parents[1]
        spec = importlib.util.spec_from_file_location(
            'oomwoo_coverage_regression_launch',
            pkg / 'launch/coverage_regression.launch.py')
        self.module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.module)
        desc = self.module.generate_launch_description()
        self.opaque = [e for e in desc.entities if isinstance(e, OpaqueFunction)]
        self.assertEqual(len(self.opaque), 1)

    def nodes(self, source):
        ctx = LaunchContext()
        ctx.launch_configurations['covered_source'] = source
        actions = self.opaque[0].execute(ctx)
        return ctx, {_text(n.node_executable, ctx): n for n in actions}

    def test_remap_helper(self):
        remap = self.module.covered_remap
        self.assertEqual(remap('truth'), '/coverage_meter/covered_grid')
        self.assertEqual(remap('estimate'), '/coverage_estimator/covered_grid')
        self.assertEqual(remap('none'), '/covered_grid_none')
        with self.assertRaises(RuntimeError):
            remap('bogus')
        ratio = self.module.ratio_remap
        self.assertEqual(ratio('truth'), '/coverage_meter/ratio')
        self.assertEqual(ratio('estimate'), '/coverage_estimator/ratio')
        self.assertEqual(ratio('none'), '/coverage_ratio_none')
        with self.assertRaises(RuntimeError):
            ratio('bogus')

    def test_truth_remapping_list_is_unchanged_from_jazzy(self):
        from oomwoo_sim_support.keepout_config import MASK_TOPIC
        ctx, actions = self.nodes('truth')
        rules = [(_text(a, ctx), _text(b, ctx))
                 for a, b in actions['coverage_planner']._Node__remappings]
        self.assertEqual(rules, [
            ('map', '/map'),
            ('coverage_ratio', '/coverage_meter/ratio'),
            ('covered_grid', '/coverage_meter/covered_grid'),
            ('navigate_to_pose', '/navigate_to_pose'),
            ('keepout_filter_mask', MASK_TOPIC)])

    def test_planner_remapping_follows_covered_source(self):
        for source, topic, ratio in (
                ('truth', '/coverage_meter/covered_grid', '/coverage_meter/ratio'),
                ('estimate', '/coverage_estimator/covered_grid',
                 '/coverage_estimator/ratio'),
                ('none', '/covered_grid_none', '/coverage_ratio_none')):
            ctx, actions = self.nodes(source)
            remaps = _remaps(actions['coverage_planner'], ctx)
            self.assertEqual(remaps['covered_grid'], topic, source)
            self.assertEqual(remaps['coverage_ratio'], ratio, source)

    def test_estimator_only_starts_for_estimate(self):
        for source, expected in (('truth', False), ('none', False),
                                 ('estimate', True)):
            _, actions = self.nodes(source)
            self.assertEqual('coverage_estimator' in actions, expected, source)

    def test_bogus_value_is_rejected(self):
        with self.assertRaises(RuntimeError):
            self.nodes('bogus')
