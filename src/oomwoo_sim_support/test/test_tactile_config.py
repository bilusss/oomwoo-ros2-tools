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

"""The opt-in tactile (bump) layer overlay for the simulator's Nav2 global costmap."""
import os
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from oomwoo_sim_support.tactile_config import build_tactile_overlay, COSTMAP_TOPIC, LAYER
import pytest
import yaml

SIM_PARAMS = os.path.join(
    get_package_share_directory('oomwoo_sim_support'), 'config', 'nav2_params.yaml')


def _overlay(src, out):
    return yaml.safe_load(Path(build_tactile_overlay(src, output_dir=out)).read_text())


def test_the_global_costmap_gets_the_layer_just_before_inflation(tmp_path):
    nav = _overlay(SIM_PARAMS, tmp_path)
    src = yaml.safe_load(Path(SIM_PARAMS).read_text())
    old = src['global_costmap']['global_costmap']['ros__parameters']['plugins']
    new = nav['global_costmap']['global_costmap']['ros__parameters']['plugins']
    i = old.index('inflation_layer')
    assert new == old[:i] + [LAYER] + old[i:]
    layer = nav['global_costmap']['global_costmap']['ros__parameters'][LAYER]
    assert layer['plugin'] == 'nav2_costmap_2d::StaticLayer'
    assert layer['map_topic'] == COSTMAP_TOPIC and layer['map_subscribe_transient_local']
    # a costmap parameter: without it the layer would overwrite the map's walls
    assert nav['global_costmap']['global_costmap']['ros__parameters']['use_maximum'] is True


def test_nothing_else_changes(tmp_path):
    nav = _overlay(SIM_PARAMS, tmp_path)
    src = yaml.safe_load(Path(SIM_PARAMS).read_text())
    new = dict(nav['global_costmap']['global_costmap']['ros__parameters'])
    new.pop(LAYER)
    new.pop('use_maximum')
    new['plugins'] = [p for p in new['plugins'] if p != LAYER]
    assert new == src['global_costmap']['global_costmap']['ros__parameters']
    rest = {k: v for k, v in nav.items() if k != 'global_costmap'}
    assert rest == {k: v for k, v in src.items() if k != 'global_costmap'}


def test_refuses_a_second_layer_and_an_existing_file(tmp_path):
    first = build_tactile_overlay(SIM_PARAMS, output_dir=tmp_path)
    again = tmp_path / 'again'
    again.mkdir()
    with pytest.raises(ValueError):
        build_tactile_overlay(first, output_dir=again)
    with pytest.raises(ValueError):
        build_tactile_overlay(SIM_PARAMS, output_dir=tmp_path)
