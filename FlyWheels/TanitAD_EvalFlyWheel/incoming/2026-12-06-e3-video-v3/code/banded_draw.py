"""banded_draw.py (v3) -- sample E3's BANDED map head (near 0.1 m / mid 0.25 m / far 0.5 m) at its NATIVE cells for drawing.

The decided class of a cell follows ``tanitad.eval.map_planes.planes_from_banded`` rule for rule (thresholds 0.5): drivable = p(drv) >= .5; sidewalk = p(sdw) >= .5 and p(sdw) > p(drv);
hatch / xwalk / arrow / lane overwrite DRIVABLE cells only (that order); non-drivable edge where p(edge_h) >= .5 and the cell is not sidewalk.  ``planes_from_banded`` repeats each band cell
to the 10 cm raster (nearest-exact), so evaluating the rule on the band's own cell and looking up the cell that contains (x, y) IS the planes' value at that 10 cm cell.
Frame: x forward (row 0 = x 0), y LEFT positive; column 0 = y -30 m (RIGHT), the same grid as the GT map."""
from __future__ import annotations

import numpy as np

from tanitad.models import map_banded as MB

CI = {c: i for i, c in enumerate(MB.CHANNELS)}
# decided code -> GT-map colour index of render_r8_video.MAP_COL (0 none, 1 drivable, 2 lane, 3 xwalk, 4 arrow, 5 edge, 6 hatch, 7 walk)
CODE_TO_COL = {0: 0, MB.C_DRIVABLE: 1, MB.C_LANE: 2, MB.C_XWALK: 3, MB.C_ARROW: 4, MB.C_EDGE: 5, MB.C_HATCH: 6, MB.C_SIDEWALK: 7}


def _sig(z):
    return 1.0 / (1.0 + np.exp(-z.astype(np.float32)))


def decide_band(logits, thr=0.5):
    """[10, h, w] logits -> int16 code [h, w] by the planes_from_banded rule."""
    p = {c: _sig(logits[CI[c]]) for c in MB.PROB_CHANNELS}
    code = np.zeros(p["drv"].shape, np.int16)
    drv = p["drv"] >= thr
    sw = (p["sdw"] >= thr) & (p["sdw"] > p["drv"])
    code[drv] = MB.C_DRIVABLE
    code[sw] = MB.C_SIDEWALK
    for name, cc in (("hatch", MB.C_HATCH), ("xwalk", MB.C_XWALK), ("arrow", MB.C_ARROW), ("lane", MB.C_LANE)):
        code[(p[name] >= thr) & (code == MB.C_DRIVABLE)] = cc
    code[(p["edge_h"] >= thr) & (code != MB.C_SIDEWALK)] = MB.C_EDGE
    return code


class BandedMap:
    def __init__(self, logits, unobs, x_max=100.0, y_half=30.0):
        self.near_m = round(int(logits[0].shape[-2]) * MB.BAND_CELL_M[0], 6)
        self.geom = MB.band_geometry(x_max, y_half, self.near_m)
        self.x_max, self.y_half = float(x_max), float(y_half)
        self.codes = [decide_band(np.asarray(z), 0.5) for z in logits]
        self.unobs = [np.asarray(u).astype(bool) for u in unobs]
        for g, c in zip(self.geom, self.codes):
            assert c.shape == (g.rows, g.cols), (g.name, c.shape, (g.rows, g.cols))
        lut = np.zeros(256, np.int16)
        for k, v in CODE_TO_COL.items():
            lut[k] = v
        self.lut = lut

    def seams(self):
        """[(x_start_m, cell_m, name)] of the three bands."""
        return [(g.x0, g.cell, g.name) for g in self.geom]

    def sample(self, xy):
        """xy [N, 2] metres in the snapshot ego frame -> (code int16 [N] (-1 = outside the 100 x 60 m footprint), unobs bool [N], band int8 [N] (-1 outside))."""
        x, y = xy[:, 0], xy[:, 1]
        n = len(x)
        code = np.full(n, -1, np.int16)
        un = np.zeros(n, bool)
        band = np.full(n, -1, np.int8)
        inside_y = (y >= -self.y_half) & (y < self.y_half)
        for bi, g in enumerate(self.geom):
            m = inside_y & (x >= g.x0) & (x < g.x1)
            if not m.any():
                continue
            r = np.clip(np.floor((x[m] - g.x0) / g.cell).astype(int), 0, g.rows - 1)
            c = np.clip(np.floor((y[m] + self.y_half) / g.cell).astype(int), 0, g.cols - 1)
            code[m] = self.codes[bi][r, c]
            un[m] = self.unobs[bi][r, c]
            band[m] = bi
        return code, un, band

    def rgb(self, xy, col_table, bg):
        """colours [N, 3] float32: class colour from `col_table` (the GT map's MAP_COL), unobserved cells darkened x0.45, outside the footprint = `bg` (valid mask returned too)."""
        code, un, band = self.sample(xy)
        valid = code >= 0
        out = np.zeros((len(code), 3), np.float32) + np.asarray(bg, np.float32)
        out[valid] = np.asarray(col_table, np.float32)[self.lut[code[valid]]]
        out[valid & un] *= 0.45
        return out, valid, band
