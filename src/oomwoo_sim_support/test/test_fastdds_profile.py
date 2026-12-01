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

"""The sim's Fast DDS profile: services wait for their client's discovery."""
import importlib.util
import os
from pathlib import Path
import unittest
from unittest import mock
import xml.etree.ElementTree as ET

try:
    from launch import LaunchContext
    from launch.actions import SetEnvironmentVariable
    from launch.utilities import perform_substitutions
except ImportError:
    LaunchContext = None

# packages sim_bringup.launch.py looks up when it is loaded (as in
# test_keepout_launch_graph.py: source siblings the repo CI does not build)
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

PKG = Path(__file__).resolve().parents[1]
XML = PKG / 'config' / 'fastdds_service_wait.xml'
NS = {'f': 'http://www.eprosima.com/XMLSchemas/fastRTPS_Profiles'}
VAR = 'FASTRTPS_DEFAULT_PROFILES_FILE'


def test_service_profile_waits_seconds_for_the_client():
    root = ET.parse(XML).getroot()
    # rmw_fastrtps looks up the QoS of every service response writer under
    # this exact profile name
    service = [w for w in root.findall('f:data_writer', NS)
               if w.get('profile_name') == 'service']
    assert len(service) == 1
    rel = service[0].find('f:qos/f:reliability', NS)
    assert rel.find('f:kind', NS).text == 'RELIABLE'
    mbt = rel.find('f:max_blocking_time', NS)
    wait = (int(mbt.find('f:sec', NS).text)
            + int(mbt.find('f:nanosec', NS).text) * 1e-9)
    # the Fast DDS default, 0.1 s, is what drops change_state responses
    assert wait >= 1.0


def test_profile_overrides_nothing_but_the_service_writers():
    root = ET.parse(XML).getroot()
    assert [c.get('profile_name') for c in root] == ['service']
    assert all(c.get('is_default_profile') is None for c in root)
    # only the reliability policy is set; rmw applies the ROS QoS on top
    qos = root.find('f:data_writer/f:qos', NS)
    assert [c.tag.split('}')[1] for c in qos] == ['reliability']


def test_service_wait_stays_below_the_nav2_bond_timeout():
    # the wait blocks the server's executor, which also sends its bond
    # heartbeats; Nav2's lifecycle manager drops a node after bond_timeout (4 s)
    mbt = ET.parse(XML).getroot().find(
        'f:data_writer/f:qos/f:reliability/f:max_blocking_time', NS)
    wait = (int(mbt.find('f:sec', NS).text)
            + int(mbt.find('f:nanosec', NS).text) * 1e-9)
    assert wait < 4.0


@unittest.skipIf(LaunchContext is None, 'ROS2 Jazzy launch is unavailable')
@unittest.skipIf(bool(MISSING), f'launch packages not installed: {MISSING}')
class FastddsProfileLaunchTests(unittest.TestCase):
    """sim_bringup.launch.py points Fast DDS at the profile."""

    def setUp(self):
        spec = importlib.util.spec_from_file_location(
            'oomwoo_sim_fastdds_launch', PKG / 'launch/sim_bringup.launch.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        ctx = LaunchContext()
        self.setters = [
            a for a in module.generate_launch_description().entities
            if isinstance(a, SetEnvironmentVariable)
            and perform_substitutions(ctx, a.name) == VAR]
        self.assertEqual(len(self.setters), 1)

    def resolve(self):
        ctx = LaunchContext()
        self.setters[0].execute(ctx)
        return ctx.environment[VAR]

    def test_sets_the_installed_profile_by_default(self):
        with mock.patch.dict(os.environ, clear=False):
            os.environ.pop(VAR, None)
            value = self.resolve()
        self.assertTrue(value.endswith(
            os.path.join('oomwoo_sim_support', 'config',
                         'fastdds_service_wait.xml')), value)
        self.assertTrue(os.path.isfile(value), value)

    def test_keeps_a_profiles_file_the_caller_set(self):
        with mock.patch.dict(os.environ, {VAR: '/tmp/mine.xml'}):
            self.assertEqual(self.resolve(), '/tmp/mine.xml')
