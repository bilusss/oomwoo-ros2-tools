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

"""
Opt-in tactile obstacle layer for the simulator's Nav2 costmaps.

The LiDAR map misses what the bumpers find: a lamp base, a chair rail, the
front of a TV stand the scan sees through. bump_map (oomwoo_clean) turns
bumper contacts into /bump_map/points; this adds a marking-only ObstacleLayer
on that cloud to the global costmap, just before its inflation layer, so the
costmap's own inflation also grows the contacts and every Nav2 plan after the
first touch goes around the spot. Only the global costmap: the sim's
controller does not check collisions, and in the rolling odom-frame local
costmap a contact that nothing clears would be copied again at every AMCL
correction. Writes a NEW params file; the source is never modified.
"""
from __future__ import annotations

from pathlib import Path

import yaml

POINTS_TOPIC = '/bump_map/points'
LAYER = 'bump_layer'
# m: the one margin both sides use. bump_map leaves out a contact this close to
# a map obstacle (points_map_margin) and the planner counts such a contact as
# explained by the map (bump_map_margin); the two must agree.
MAP_MARGIN = 0.10


def parse_flag(text: str) -> bool:
    """Return the bool a launch argument spells: true/false or 1/0, any case."""
    word = str(text).strip().lower()
    if word in ('true', '1'):
        return True
    if word in ('false', '0', ''):
        return False
    raise ValueError(f"expected true/false or 1/0, got '{text}'")


def tactile_layer() -> dict:
    """Return the ObstacleLayer parameters for the bump cloud."""
    return {
        'plugin': 'nav2_costmap_2d::ObstacleLayer',
        'enabled': True,
        'observation_sources': 'bump',
        'bump': {
            'topic': POINTS_TOPIC,
            'data_type': 'PointCloud2',
            'marking': True,
            # nothing clears a contact: the LiDAR sees open floor there,
            # which is the whole point
            'clearing': False,
            'min_obstacle_height': 0.0,
            'max_obstacle_height': 2.0,
            # the cloud is in the map frame, so the "sensor" sits at the map
            # origin: the range must cover the whole map
            'obstacle_max_range': 100.0,
            'obstacle_min_range': 0.0,
            # the cloud is published at 2 Hz once there is a contact, and not
            # at all before: never a stale-sensor error
            'expected_update_rate': 0.0,
            'observation_persistence': 0.0,
        },
    }


def cable_layer() -> dict:
    """
    Return a StaticLayer for the cables cable_memory keeps (oomwoo_floor_camera).

    The grid is taken as a whole, so a cable that is forgotten leaves the costmap
    too. Under the robot it is cleared: a robot that stands too close to a cable
    must still find a way out.
    """
    return {
        'plugin': 'nav2_costmap_2d::StaticLayer',
        'enabled': True,
        'map_topic': '/cable_memory/keep_out',
        'map_subscribe_transient_local': True,
        'use_maximum': True,
        'footprint_clearing_enabled': True,
        'transform_tolerance': 5.0,
    }


def build_tactile_overlay(nav_params_file: str | Path, *,
                          output_dir: str | Path, layer: str = LAYER,
                          layer_params: dict | None = None) -> Path:
    """Write a NEW Nav2 params file with the bump layer in the global costmap."""
    nav = yaml.safe_load(Path(nav_params_file).read_text(encoding='utf-8'))
    if not isinstance(nav, dict):
        raise ValueError('invalid Nav2 parameters')
    for costmap in ('global_costmap',):
        try:
            params = nav[costmap][costmap]['ros__parameters']
            plugins = list(params['plugins'])
        except (KeyError, TypeError) as ex:
            raise ValueError(f'missing {costmap} plugins') from ex
        if layer in plugins or layer in params:
            raise ValueError(f'{costmap} already has a {layer}')
        # before the first inflation layer, so the contacts are inflated too
        inflation = [i for i, name in enumerate(plugins)
                     if 'InflationLayer' in str(
                         (params.get(name) or {}).get('plugin', ''))]
        at = inflation[0] if inflation else len(plugins)
        plugins.insert(at, layer)
        params['plugins'] = plugins
        params[layer] = layer_params or tactile_layer()
    target = Path(output_dir)
    if not target.is_dir():
        raise ValueError('output directory must exist')
    outfile = target / 'nav2_params_with_tactile.yaml'
    if outfile.exists():
        raise ValueError('refuse to overwrite existing overlay')
    outfile.write_text(yaml.safe_dump(nav, sort_keys=False), encoding='utf-8')
    return outfile
