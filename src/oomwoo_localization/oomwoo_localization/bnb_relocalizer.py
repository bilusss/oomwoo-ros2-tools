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
"""
Global relocalization by correlative scan matching with branch-and-bound.

Pure mechanism: given an occupancy map and one laser scan, return the pose
(x, y, theta) that best aligns the scan to the map, searched EXHAUSTIVELY over
the whole map and all headings -- so the answer is the global optimum of the
discretized search, not a lucky local basin (Olson 2009 correlative matching;
Hess et al. 2016 branch-and-bound, as in Cartographer). No ROS, no scipy, so it
unit-tests offline. Policy (when to relocalize, what to do when ambiguous) lives
elsewhere; this file only finds the best pose and how confident that is.

Pipeline:
  build_likelihood_field  map occupied mask -> per-cell score exp(-d^2/2sigma^2)
  build_pyramid           sliding-window MAX grids (each an upper bound)
  match_exhaustive        brute-force correlation over (x, y, theta) -- oracle
  match_bnb               branch-and-bound; provably same argmax, far less work
"""

import math

import numpy as np

BATCH = 256      # blocks per numpy call: few enough to stay in the CPU's cache


def _shift(a, dr, dc):
    """Return a shifted so out[i, j] = a[i + dr, j + dc], zero-filled."""
    h, w = a.shape
    out = np.zeros_like(a)
    gi0, gi1 = max(0, -dr), min(h, h - dr)
    gj0, gj1 = max(0, -dc), min(w, w - dc)
    if gi0 < gi1 and gj0 < gj1:
        out[gi0:gi1, gj0:gj1] = a[gi0 + dr:gi1 + dr, gj0 + dc:gj1 + dc]
    return out


def _sliding_max_2d(a, win):
    """Return the square sliding-window max: out[i, j] = max a[i:i+win, j:j+win]."""
    if win <= 1:
        return a.copy()
    out = a
    for axis in (0, 1):
        acc = out.copy()
        for s in range(1, win):
            acc = np.maximum(acc, _shift(out, s, 0) if axis == 0
                             else _shift(out, 0, s))
        out = acc
    return out


def build_likelihood_field(occ, resolution, sigma_m, truncate=3.0):
    """Return a [0, 1] score grid: exp(-d^2/2sigma^2), d = metres to a wall."""
    h, w = occ.shape
    rad = int(math.ceil(truncate * sigma_m / resolution))
    occf = occ.astype(float)
    field = np.zeros((h, w), dtype=float)
    for di in range(-rad, rad + 1):
        for dj in range(-rad, rad + 1):
            d2 = (di * resolution) ** 2 + (dj * resolution) ** 2
            val = math.exp(-d2 / (2.0 * sigma_m * sigma_m))
            np.maximum(field, val * _shift(occf, di, dj), out=field)
    return field


def build_pyramid(field, levels):
    """Return [field, maxpool(win=2), maxpool(win=4), ...] for BnB bounds."""
    return [field] + [_sliding_max_2d(field, 1 << d)
                      for d in range(1, levels + 1)]


def _offsets(scan_xy, theta, resolution):
    """Rotate the scan by theta and return integer (row, col) cell offsets."""
    c, s = math.cos(theta), math.sin(theta)
    rx = c * scan_xy[:, 0] - s * scan_xy[:, 1]
    ry = s * scan_xy[:, 0] + c * scan_xy[:, 1]
    drow = np.floor(ry / resolution).astype(np.int64)
    dcol = np.floor(rx / resolution).astype(np.int64)
    return drow, dcol


def default_thetas(scan_xy, resolution):
    """Return a full-circle heading grid stepped so the far beam moves <1 cell."""
    reach = float(np.hypot(scan_xy[:, 0], scan_xy[:, 1]).max())
    step = resolution / max(reach, resolution)
    n = int(math.ceil(2.0 * math.pi / step))
    return np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)


def _score_grid(field, drow, dcol):
    """Correlate one rotated scan over every translation: acc[i,j] = sum hits."""
    h, w = field.shape
    acc = np.zeros((h, w), dtype=float)
    for dr, dc in zip(drow.tolist(), dcol.tolist()):
        acc += _shift(field, dr, dc)
    return acc


def _cell_to_world(gi, gj, resolution, origin):
    return origin[0] + gj * resolution, origin[1] + gi * resolution


def match_exhaustive(field, resolution, origin, scan_xy, thetas=None):
    """
    Brute-force correlation over (x, y, theta); the reference oracle.

    Return dict: pose, score, and runner_up (best score/pose in a different
    cluster, for a confidence margin).
    """
    if thetas is None:
        thetas = default_thetas(scan_xy, resolution)
    best = (-1.0, 0, 0, 0.0)                 # score, gi, gj, theta
    peaks = []                               # per-theta top-1 (score, gi, gj, th)
    for th in thetas:
        drow, dcol = _offsets(scan_xy, th, resolution)
        acc = _score_grid(field, drow, dcol)
        gi, gj = np.unravel_index(int(np.argmax(acc)), acc.shape)
        sc = float(acc[gi, gj])
        peaks.append((sc, int(gi), int(gj), float(th)))
        if sc > best[0]:
            best = (sc, int(gi), int(gj), float(th))
    x, y = _cell_to_world(best[1], best[2], resolution, origin)
    runner = _runner_up(peaks, best, resolution, origin)
    return {'pose': (x, y, best[3]), 'score': best[0],
            'n_beams': int(scan_xy.shape[0]), 'runner_up': runner}


def _runner_up(peaks, best, resolution, origin, exclude_m=0.5):
    """Best peak in a spatially distinct cluster from the winner."""
    bx, by = _cell_to_world(best[1], best[2], resolution, origin)
    out = (0.0, None)
    for sc, gi, gj, th in peaks:
        x, y = _cell_to_world(gi, gj, resolution, origin)
        if math.hypot(x - bx, y - by) >= exclude_m and sc > out[0]:
            out = (sc, (x, y, th))
    return {'score': out[0], 'pose': out[1]}


def prepare(field, resolution, max_range, levels=4):
    """
    Precompute the padded max-pool pyramid a map needs for match_bnb.

    Zero-pad so every beam's window is in-array at every base cell -- otherwise
    an off-grid beam gets dropped and the max-pool stops being an upper bound
    (under-counting prunes valid optima). Do this once per map; reuse per scan.
    """
    pad = int(math.ceil(max_range / resolution)) + (1 << levels) + 1
    padded = np.pad(field, pad)
    return {'pyramid': build_pyramid(padded, levels), 'pad': pad,
            'levels': levels, 'shape': field.shape}


def match_bnb(prep, resolution, origin, scan_xy, thetas=None, exclude=None):
    """
    Branch-and-bound correlative match; same argmax as match_exhaustive.

    Return dict: pose, score, n_beams. Depth-first over blocks of cells, all
    headings together, highest max-pooled upper bound first; a block that cannot
    beat the best leaf is dropped. Blocks are scored a BATCH at a time, so numpy
    does the work and not the interpreter.
    exclude=(x, y, radius) skips leaves within radius of (x, y) -- run once
    normally, then again excluding the winner to get the runner-up cluster for
    a confidence margin.
    """
    if thetas is None:
        thetas = default_thetas(scan_xy, resolution)
    pad, levels, (h, w) = prep['pad'], prep['levels'], prep['shape']
    row = prep['pyramid'][0].shape[1]
    grids = [grid.ravel() for grid in prep['pyramid']]
    # per heading: where each beam ends in such a grid for a robot in cell (0, 0)
    ends = np.empty((len(thetas), scan_xy.shape[0]), dtype=np.int64)
    for k, th in enumerate(thetas):
        drow, dcol = _offsets(scan_xy, th, resolution)
        ends[k] = (drow + pad) * row + dcol + pad
    best = {'pose': None, 'score': -1.0, 'n_beams': int(scan_xy.shape[0])}

    def search(level, k, gi, gj):
        """Look for a better leaf in the blocks at (gi, gj) with heading k."""
        if exclude is not None:             # not where all of the block is too near
            x, y = _cell_to_world(gi, gj, resolution, origin)
            side = ((1 << level) - 1) * resolution
            dx = np.maximum(abs(x - exclude[0]), abs(x + side - exclude[0]))
            dy = np.maximum(abs(y - exclude[1]), abs(y + side - exclude[1]))
            far = np.hypot(dx, dy) >= exclude[2]
            k, gi, gj = k[far], gi[far], gj[far]
        cell = gi * row + gj
        ub = np.empty(len(k))
        for a in range(0, len(k), BATCH):
            b = slice(a, a + BATCH)
            ub[b] = grids[level][cell[b, None] + ends[k[b]]].sum(axis=1)
        order = np.argsort(-ub)
        for a in range(0, len(k), BATCH):
            n = order[a:a + BATCH]
            n = n[ub[n] > best['score']]
            if not n.size:
                return                      # sorted: nothing better is left
            if level == 0:
                x, y = _cell_to_world(int(gi[n[0]]), int(gj[n[0]]), resolution, origin)
                best.update(pose=(x, y, thetas[k[n[0]]]), score=float(ub[n[0]]))
                return
            off = 1 << (level - 1)
            ci = (gi[n, None] + [0, 0, off, off]).ravel()
            cj = (gj[n, None] + [0, off, 0, off]).ravel()
            on_map = (ci < h) & (cj < w)
            search(level - 1, np.repeat(k[n], 4)[on_map], ci[on_map], cj[on_map])

    step = 1 << levels
    search(levels, *(v.ravel() for v in np.meshgrid(
        np.arange(len(thetas)), np.arange(0, h, step), np.arange(0, w, step),
        indexing='ij')))
    return best
