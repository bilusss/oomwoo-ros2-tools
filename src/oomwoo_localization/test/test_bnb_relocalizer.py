# Copyright 2026 makerspet.com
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
"""Branch and bound against brute force: the same best score, over random rooms."""

import math

import numpy as np

from oomwoo_localization import bnb_relocalizer as bnb

import pytest

RES = 0.05
ORIGIN = (-1.0, 0.5)


def _room(rng, h, w):
    occ = np.zeros((h, w), dtype=bool)
    occ[0, :] = occ[-1, :] = occ[:, 0] = occ[:, -1] = True
    for _ in range(6):
        i, j = rng.integers(0, h - 6), rng.integers(0, w - 6)
        occ[i:i + rng.integers(1, 6), j:j + rng.integers(1, 6)] = True
    return occ


def _scan(rng, occ, n=40):
    """Return points on walls as a robot at a random pose sees them, some of them wrong."""
    walls = np.argwhere(occ) * RES
    hits = walls[rng.integers(0, len(walls), n)][:, ::-1]
    hits[:n // 8] += rng.normal(0.0, 0.5, (n // 8, 2))
    x, y = rng.uniform(0.3, occ.shape[1] * RES - 0.3), rng.uniform(0.3, occ.shape[0] * RES - 0.3)
    c, s, d = math.cos(1.1), math.sin(1.1), hits - [x, y]
    return np.stack([c * d[:, 0] + s * d[:, 1], c * d[:, 1] - s * d[:, 0]], axis=1)


def _brute_force(field, scan, thetas, exclude):
    """Return the best score of all cells and headings, without those near exclude."""
    y, x = np.mgrid[:field.shape[0], :field.shape[1]] * RES
    far = np.hypot(x + ORIGIN[0] - exclude[0], y + ORIGIN[1] - exclude[1]) >= exclude[2]
    return max(bnb._score_grid(field, *bnb._offsets(scan, th, RES))[far].max()
               for th in thetas)


@pytest.mark.parametrize('seed', range(6))
def test_same_answer_as_brute_force(seed):
    rng = np.random.default_rng(seed)
    occ = _room(rng, int(rng.integers(35, 70)), int(rng.integers(35, 70)))
    scan, thetas = _scan(rng, occ), np.linspace(0.0, 2.0 * math.pi, 90, endpoint=False)
    field = bnb.build_likelihood_field(occ, RES, 0.10)
    reach = float(np.hypot(scan[:, 0], scan[:, 1]).max())
    prep = bnb.prepare(field, RES, reach, 4)

    oracle = bnb.match_exhaustive(field, RES, ORIGIN, scan, thetas)
    best = bnb.match_bnb(prep, RES, ORIGIN, scan, thetas)
    assert best['pose'] == pytest.approx(oracle['pose'])
    assert best['score'] == pytest.approx(oracle['score'])

    near = (*best['pose'][:2], 0.5)
    second = bnb.match_bnb(prep, RES, ORIGIN, scan, thetas, exclude=near)
    assert math.dist(second['pose'][:2], near[:2]) >= 0.5
    assert second['score'] == pytest.approx(_brute_force(field, scan, thetas, near))


def test_nothing_is_left_when_all_of_the_map_is_excluded():
    occ = _room(np.random.default_rng(1), 20, 20)
    prep = bnb.prepare(bnb.build_likelihood_field(occ, RES, 0.10), RES, 2.0, 4)
    scan = _scan(np.random.default_rng(2), occ)
    assert bnb.match_bnb(prep, RES, ORIGIN, scan, exclude=(0.0, 0.0, 9.0))['pose'] is None
