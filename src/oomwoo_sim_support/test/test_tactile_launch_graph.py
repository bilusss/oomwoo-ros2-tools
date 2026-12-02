# Copyright 2026 bilusss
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

"""Launch graph checks for tactile:=true: no Gazebo spawn or motor activity."""
import importlib.util
from pathlib import Path
import tempfile
import unittest

from oomwoo_sim_support.keepout_config import _pgm
import yaml

try:
    from launch import LaunchContext
    from launch.actions import OpaqueFunction, SetLaunchConfiguration
    from launch_ros.actions import Node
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
    for name in LAUNCH_PKGS:
        try:
            get_package_share_directory(name)
        except PackageNotFoundError:
            missing.append(name)
    return missing


MISSING = _missing_packages() if LaunchContext is not None else []


@unittest.skipIf(LaunchContext is None, 'ROS2 Jazzy launch is unavailable')
@unittest.skipIf(bool(MISSING), f'launch packages not installed: {MISSING}')
class TactileLaunchGraphTests(unittest.TestCase):
    """Evaluate the tactile branch of sim_bringup without starting the sim."""

    def setUp(self):
        self.pkg = Path(__file__).resolve().parents[1]
        spec = importlib.util.spec_from_file_location(
            'oomwoo_sim_tactile_launch', self.pkg / 'launch/sim_bringup.launch.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.opaque = [a for a in module.generate_launch_description().entities
                       if isinstance(a, OpaqueFunction)]

    def evaluate(self, tactile, mask=''):
        ctx = LaunchContext()
        for key, value in {
            'robot_model': 'oomwoo_one', 'keepout_mask': mask, 'tactile': tactile,
            'map': str(self.pkg / 'maps/test_room.yaml'),
            'nav2_params_file': str(self.pkg / 'config/nav2_params.yaml'),
            'x_pose': '0.0', 'y_pose': '0.0', 'yaw': '0.0',
            'world': 'unused', 'with_nav': 'true', 'gui': 'false',
        }.items():
            ctx.launch_configurations[key] = value
        actions = self.opaque[0].execute(ctx)
        for a in actions:
            if isinstance(a, SetLaunchConfiguration):
                a.execute(ctx)
        params = yaml.safe_load(Path(
            ctx.launch_configurations['nav2_params_file']).read_text())
        return actions, params

    def test_default_is_unchanged(self):
        actions, params = self.evaluate('false')
        self.assertEqual(len(actions), 6)
        for name in ('global_costmap', 'local_costmap'):
            self.assertNotIn(
                'bump_layer', params[name][name]['ros__parameters']['plugins'])

    def test_tactile_adds_bump_map_and_the_layer(self):
        actions, params = self.evaluate('true')
        nodes = [a for a in actions if isinstance(a, Node)
                 and a.node_executable == 'bump_map']
        self.assertEqual(len(nodes), 1)
        plugins = params['global_costmap']['global_costmap']['ros__parameters']['plugins']
        self.assertEqual(plugins[-2:], ['bump_layer', 'inflation_layer'])
        self.assertNotIn(
            'bump_layer', params['local_costmap']['local_costmap']['ros__parameters']['plugins'])

    def test_tactile_goes_on_top_of_a_keepout_mask(self):
        with tempfile.TemporaryDirectory() as tmp_name:
            tmp = Path(tmp_name)
            mapdata = yaml.safe_load((self.pkg / 'maps/test_room.yaml').read_text())
            width, height, _ = _pgm(self.pkg / 'maps' / mapdata['image'])
            pix = bytearray([255] * (width * height))
            pix[(height // 2) * width + width // 2] = 0
            (tmp / 'mask.pgm').write_bytes(f'P5\n{width} {height}\n255\n'.encode() + pix)
            mapdata['image'] = 'mask.pgm'
            (tmp / 'mask.yaml').write_text(yaml.safe_dump(mapdata))
            _, params = self.evaluate('true', str(tmp / 'mask.yaml'))
        for name in ('global_costmap', 'local_costmap'):
            p = params[name][name]['ros__parameters']
            self.assertEqual(p['filters'], ['keepout_filter', 'keepout_inflation'])
        self.assertIn(
            'bump_layer', params['global_costmap']['global_costmap']['ros__parameters']['plugins'])
