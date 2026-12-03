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
front of a TV stand the scan sees through. bump_map (oomwoo_clean) draws the
contacts the map does not explain into /bump_map/costmap, a grid with /map's
geometry; this adds a StaticLayer on that grid to the global costmap, just
before its inflation layer, so the costmap's own inflation also grows the
contacts and every Nav2 plan after the first touch goes around the spot. A
StaticLayer, not a marking ObstacleLayer, because a contact can go again: when
the robot drives through the spot (a pushed shoe, a misplaced estimate),
bump_map sends the grid without it. The costmap gets use_maximum: true (a
costmap parameter that only static layers read; Nav2's default false makes
every StaticLayer overwrite the cells below it, which would wipe the map's
walls), and the grid has no information outside the contacts, so the layer
only ever adds cost. The map's own static layer comes first and is unchanged
by it (on the freshly reset costmap the maximum and an overwrite agree).
Only the global costmap: the sim's controller does not check collisions.
Like any StaticLayer it counts as current only once its first grid arrived,
and Nav2's planner waits for that: bump_map sends an empty grid as soon as it
has /map. Writes a NEW params file; the source is never modified.
"""
from __future__ import annotations

from pathlib import Path

import yaml

COSTMAP_TOPIC = '/bump_map/costmap'
LAYER = 'bump_layer'


def tactile_layer() -> dict:
    """Return the StaticLayer parameters for bump_map's costmap grid."""
    return {
        'plugin': 'nav2_costmap_2d::StaticLayer',
        'enabled': True,
        'map_topic': COSTMAP_TOPIC,
        # bump_map latches the grid and sends it whole on every change
        'map_subscribe_transient_local': True,
        'subscribe_to_updates': False,
    }


def build_tactile_overlay(nav_params_file: str | Path, *,
                          output_dir: str | Path) -> Path:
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
        if LAYER in plugins or LAYER in params:
            raise ValueError(f'{costmap} already has a {LAYER}')
        # before the first inflation layer, so the contacts are inflated too
        inflation = [i for i, name in enumerate(plugins)
                     if 'InflationLayer' in str(
                         (params.get(name) or {}).get('plugin', ''))]
        at = inflation[0] if inflation else len(plugins)
        plugins.insert(at, LAYER)
        params['plugins'] = plugins
        params[LAYER] = tactile_layer()
        # static layers then take the maximum instead of overwriting
        params['use_maximum'] = True
    target = Path(output_dir)
    if not target.is_dir():
        raise ValueError('output directory must exist')
    outfile = target / 'nav2_params_with_tactile.yaml'
    if outfile.exists():
        raise ValueError('refuse to overwrite existing overlay')
    outfile.write_text(yaml.safe_dump(nav, sort_keys=False), encoding='utf-8')
    return outfile
