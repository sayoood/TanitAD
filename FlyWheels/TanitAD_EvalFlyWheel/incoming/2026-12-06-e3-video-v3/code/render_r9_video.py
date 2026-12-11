"""render_r9_video.py -- refcv9 (E3, K2DC02) EVIDENCE video: camera + trajectory FAN + selected + GT, BEV (predicted map, predicted vs GT boxes, ego, fan), tactical panel, HUD.  CPU only.

ADAPTED from render_r8_video.py (same fonts / dashed / ffmpeg / title-card helpers and the cylindrical rig projection of r8v_geom.py); the Episode class is NEW because refcv9's
heads differ from refcv8's (1 m map channels instead of the 0.25 m class raster; a 149-candidate fan with a selection score) and because nothing here needs the refcv8 baselines.

TIER (stamped on every frame): OPEN LOOP on LOGGED eval139 frames (per-window model inference; no action-closed / T1 rollout panel exists in this video).  The car in the video is the LOGGED car; the model does not drive it.  Not closed-loop driving.

DATA (every panel states its tensor on screen / in README.md):
  plan snapshots   heads_ep###.npz from dump_heads_r9.py (CPU forward of model_ema.pt, one window every 5th row = 2 Hz, the E3 read's own windows).  The plan / fan of a snapshot is HELD and
                   re-expressed in the current ego frame with the logged poses (age printed); no interpolation between snapshots, nothing before the first / after the last window.
  fan              out_anchor_traj [149, 8, 2] (the candidate bank the scorer ranks), colour = out_sel_score [149]; selected = out_traj [8, 2] (the plan the read scores).
  map              perception.map_chan_1m [5, 100, 60]: drivable p, drivable signed-distance, sidewalk p, lane p, unobserved (1 m cells, x 0..100 m, y +-30 m).  The checkpoint's 0.25 m class raster
                   (map_hires_logits) is NOT emitted by the refcv9 forward -- reported gap.
  objects          perception.box_slots: presence / box3d [x y z l w h yaw] (300 slots), drawn at p >= --box-p-thr (default 0.266 = the E3 read's own box3d P=R detection gate, refcv8_det_presence_gates_train.json); GT = obstacle.offline footprints (B1 3-D join).
  tactical         tacv6_lat/lon_logits (v6 behaviour decoder, softmax), sigmoid(tacv6_goal_logits) [22], goal_point_tac, the FED nav token; GT lat/lon labels from the v8 eval labels (extras lat_v7 / lon_v7).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r8v_data as D  # noqa: E402
import r8v_feed as FEED  # noqa: E402
import r8v_geom as G  # noqa: E402
import r9v_data as D9  # noqa: E402
import banded_draw as BD  # noqa: E402
import render_r8_video as R8  # noqa: E402  (fonts, txt, dashed, ffmpeg, title cards, palette)
from render_r8_video import W, H, txt, dashed, font, F_H, F_N, F_S, F_XS, F_SM, F_NM, BG, PANEL, EDGE, FG, DIM, GT, AGENT, BAD, GOOD  # noqa: E402

CKPT_ID = "refcv9 E3 (K2DC02) EMA step 73,280  sha256 1cb94f07"
TIER = "OPEN-LOOP, logged frames - the car is the LOGGED car, not closed-loop driving (per-window model inference, no action-closed rollout shown)"
TITLE_H = 52
CAM_RECT = (0, TITLE_H, 1280, 520)
BEV_RECT = (1280, TITLE_H, 640, 520)
ROW2_Y = TITLE_H + 520
ROW2_H = H - ROW2_Y
TAC_RECT = (0, ROW2_Y, 680, ROW2_H)
PMAP_RECT = (680, ROW2_Y, 300, ROW2_H)
GMAP_RECT = (980, ROW2_Y, 300, ROW2_H)
HUD_RECT = (1280, ROW2_Y, 640, ROW2_H)
CAM_SCALE = 1.25
SEL = (255, 140, 0)
PRED = (255, 170, 60)
GOALC = (255, 90, 220)
SLOT_TICKS = [round(s / D.DT) - 1 for s in D.SLOT_S8]
LAT_N, LON_N = D.LAT_NAMES, D.LON_NAMES


def _goal_names():
    sys.path.insert(0, os.environ.get("R9V_TREE", "C:/Users/Admin/e3video_work/work/tree") + "/stack")
    from tanitad.models import vocab_v7 as V
    return tuple(V.TACTICAL_GOAL_TOKENS_V7)


def score_colors(sc):
    """selection score [K] -> RGB [K,3]: low = dim indigo, high = bright yellow (robust 2..98 percentile range)."""
    lo, hi = np.percentile(sc, 2), np.percentile(sc, 98)
    t = np.clip((sc - lo) / max(hi - lo, 1e-9), 0, 1)[:, None]
    a, b, c = np.array([70, 60, 170.0]), np.array([40, 200, 190.0]), np.array([255, 240, 60.0])
    return np.where(t < 0.5, a + (b - a) * (t / 0.5), b + (c - b) * ((t - 0.5) / 0.5)).astype(np.uint8)


class Episode9:
    def __init__(self, bank: D9.R9Bank, ci: int, heads_dir: str, box_thr=0.266, tag="", roll_dir=None):
        self.B, self.ci, self.box_thr = bank, int(ci), float(box_thr)
        self.T = bank.local_episode(ci, roll_dir) if roll_dir else bank.thor_episode(ci)      # v3: per-frame dumps carry their OWN roll (GT, labels, fed nav on every row); Thor = control
        self._bm_cache = {}
        self.frames, self.raw_poses = bank.frames(ci)
        assert np.abs(self.raw_poses[D.K:] - self.T["poses"]).max() < 1e-4, "raw poses[2:] != decisions ep_poses"
        self.R = len(self.frames)
        self.cam = G.CylCam.from_extrinsics(bank.extrinsics(ci))
        mg = bank.map_gt(ci)
        self.map_frac = None if mg is None else mg[0]
        z = np.load(Path(heads_dir) / f"heads_ep{self.ci:03d}.npz")
        self.H = {k: z[k] for k in z.files}
        self.ws = self.H["ws"].astype(int)
        self.n = len(self.ws)
        self.has_banded = "mapbanded_logits_0" in self.H
        self.win_dt = float(np.median(np.diff(self.ws))) * D.DT if self.n > 1 else 0.5
        tw = {int(w): i for i, w in enumerate(self.T["ws"])}
        self.ti = [tw[int(w)] for w in self.ws]                       # row of each heads window in the Thor decisions arrays
        self.goal_names = _goal_names()
        self.tag = tag
        self._check()
        self._precompute()

    def _check(self):
        T, Hh = self.T, self.H
        # feed parity per window: the heads' FED token / r8_nav equal the Thor roll's own sidecar (the E3 read's feed)
        bad = [int(w) for j, w in enumerate(self.ws) if int(Hh["nav_cmd_fed"][j]) != int(T["nav_fed"][self.ti[j]]) or
               float(np.abs(Hh["r8_nav"][j].astype(np.float64) - T["r8_nav_fed"][self.ti[j]]).max()) > 1e-6]
        if bad:
            raise SystemExit(f"ep{self.ci}: heads fed nav != Thor sidecar at ws {bad[:5]} (n={len(bad)})")
        v0d = float(np.abs(Hh["v0"] - T["v0"][self.ti]).max())
        if v0d > 1e-3:
            raise SystemExit(f"ep{self.ci}: heads v0 != Thor v0 (max diff {v0d:.4g}): another window / pose clock")
        self.ctl = {"v0_max_abs_diff": v0d, "n_windows": self.n, "n_fed_token_differs_from_clip": int((T["nav_fed"][self.ti] != T["nav_clip"][self.ti]).sum())}
        if "ctl_local_vs_thor" in T:
            self.ctl["local_vs_thor"] = T["ctl_local_vs_thor"]
        if "feed_ref" in Hh:
            self.ctl["feed_ref_counts"] = {"2_pf_battery_and_v9": int((Hh["feed_ref"] == 2).sum()), "1_v9_only": int((Hh["feed_ref"] == 1).sum())}
        self.ctl["n_rows_nav_args_unknown"] = int((~Hh["r8_nav_known"].astype(bool)).sum())

    def _precompute(self):
        T, Hh, n = self.T, self.H, self.n
        gt8 = np.zeros((n, 8, 2)); gv = np.zeros((n, 8), bool)
        for j in range(n):
            t = self.ti[j]
            gt8[j] = D.to_ego(T["gt_world"][t][SLOT_TICKS][:, :2], T["pose_last"][t])
            gv[j] = T["gt_valid"][t][SLOT_TICKS]
        self.gt8, self.gv8 = gt8, gv
        self.plan8 = Hh["out_traj"].astype(np.float64)                 # the SELECTED plan of THIS dump (CPU forward)
        err = np.linalg.norm(self.plan8 - gt8, axis=-1)                # [n, 8] displacement error per slot
        self.err_slot = np.where(gv, err, np.nan)
        self.ade2 = np.nanmean(self.err_slot[:, :4], axis=1)           # 0.5..2 s
        self.ade6 = np.where(gv.all(1), err.mean(1), np.nan)           # 0.5..6 s, only when GT covers all 8 slots
        sp = np.linalg.norm(self.plan8[:, 1], axis=1) / 1.0           # plan-implied mean speed over the first second (slot 1.0 s)
        self.tgt_speed = sp
        # control vs the Thor GPU roll: informational (sampler draw + device)
        cm = np.asarray(T["thor_common"])[self.ti] if "thor_common" in T else np.ones(n, bool)      # windows that also exist in the Thor bank (v3: off-stride rows have no Thor counterpart)
        self.ctl["n_windows_with_thor_control"] = int(cm.sum())
        if cm.any():
            self.ctl["selected_plan_vs_thor_banked_m"] = float(np.linalg.norm(self.plan8[cm] - T["plan8_thor"][self.ti][cm], axis=-1).mean())
            self.ctl["sel_idx_equal_thor_frac"] = float((Hh["out_sel_idx"].astype(int)[cm] == T["sel_idx_thor"][self.ti][cm]).mean())
            self.ctl["tactical_argmax_equal_thor_frac"] = float(np.mean([(Hh["out_tacv6_lat_logits"][j].argmax() == T["lat_logits_thor"][self.ti[j]].argmax()) and
                                                                          (Hh["out_tacv6_lon_logits"][j].argmax() == T["lon_logits_thor"][self.ti[j]].argmax()) for j in np.where(cm)[0]]))
        a = Hh["out_anchor_traj"].astype(np.float64)
        si = Hh["out_sel_idx"].astype(int)
        self.ctl["selected_equals_fan_row_max_abs_m"] = float(np.abs(a[np.arange(n), si] - self.plan8).max())
        self.ctl["sel_is_argmax_score_frac"] = float((Hh["out_sel_score"].argmax(1) == si).mean())

    def held(self, raw):
        row = raw - D.K
        if row < self.ws[0] or row > self.ws[-1] + 4:
            return None, None
        j = int(np.searchsorted(self.ws, row, side="right") - 1)
        j = max(j, 0)
        return j, int(row - self.ws[j])

    def pose_of_window(self, j):
        return self.raw_poses[int(self.ws[j]) + D.K]

    def reframe_to(self, P, j, raw):
        return D.reframe(np.asarray(P, np.float64), self.pose_of_window(j), self.raw_poses[raw])

    def gt_future(self, raw, horizon=60):
        hi = min(raw + horizon, self.R - 1)
        return D.to_ego(self.raw_poses[raw + 1:hi + 1, :2], self.raw_poses[raw]) if hi > raw else np.zeros((0, 2))

    def cam_polys(self, xy_cur):
        c, r, v = self.cam.project_ground(xy_cur)
        return [np.stack([c[a:b + 1], r[a:b + 1]], 1) for a, b in G.runs(v) if b > a]

    def fan_cur(self, j, raw, step=0.8):
        """fan rows [(poly_xy_cur [M,2])] re-expressed in the current ego frame, starting at the snapshot origin."""
        A = self.H["out_anchor_traj"][j].astype(np.float64)
        out = []
        for k in range(A.shape[0]):
            P = np.vstack([[0.0, 0.0], A[k]])
            out.append(G.densify(self.reframe_to(P, j, raw), step=step, include_origin=False))
        return out

    def boxes(self, j, raw):
        Hh = self.H
        p = 1.0 / (1.0 + np.exp(-Hh["perc_box_slots_presence_logit"][j].astype(np.float64)))
        # v2 (PI remark 5): the SHIPPED post-hoc NMS (box3d: centre radius 2.5 m, p_floor 0.05, all classes together) THEN the post-NMS gate 0.2165 (refcv8_det_nms_train.json); class = argmax of the 10-way head
        from tanitad.eval.detection_nms import centre_nms_keep
        from tanitad.models.agent_slots import AGENT_CLASSES
        keep = centre_nms_keep(p, Hh["perc_box_slots_box3d"][j][:, :2].astype(np.float64), 2.5, 0.05)
        sel = np.where(keep & (p >= 0.21648472547531128))[0]
        if not len(sel):
            return []
        cn = [AGENT_CLASSES[int(k)] for k in np.argmax(Hh["perc_box_slots_cls_logits"][j][sel], axis=1)]
        b = Hh["perc_box_slots_box3d"][j][sel].astype(np.float64)
        pf, pt = self.pose_of_window(j), self.raw_poses[raw]
        c = D.reframe(b[:, :2], pf, pt)
        yaw = b[:, 6] + (pf[2] - pt[2])
        out = []
        for (cx, cy), yw, l, w, pp, nm_ in zip(c, yaw, b[:, 3], b[:, 4], p[sel], cn):
            cs, sn = math.cos(yw), math.sin(yw)
            co = np.array([[l / 2, w / 2], [l / 2, -w / 2], [-l / 2, -w / 2], [-l / 2, w / 2], [l / 2, w / 2]])
            out.append((np.stack([cx + cs * co[:, 0] - sn * co[:, 1], cy + sn * co[:, 0] + cs * co[:, 1]], 1), float(pp), nm_))
        return out

    def gt_boxes(self, raw):
        ag = self.B.agents_at(self.ci, raw)
        if ag is None:
            return None
        out = []
        for a in ag[0]:
            cx, cy, yaw, l, wd, occ = a[:6]
            cs, sn = math.cos(yaw), math.sin(yaw)
            co = np.array([[l / 2, wd / 2], [l / 2, -wd / 2], [-l / 2, -wd / 2], [-l / 2, wd / 2], [l / 2, wd / 2]])
            out.append((np.stack([cx + cs * co[:, 0] - sn * co[:, 1], cy + sn * co[:, 0] + cs * co[:, 1]], 1), float(occ)))
        return out

    # ------------------------------------------------------------------ camera
    def draw_camera(self, img, raw, j, age):
        x0, y0, w, h = CAM_RECT
        im = Image.fromarray(self.frames[raw]).resize((w, h), Image.BILINEAR)
        ov = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        d = ImageDraw.Draw(ov)
        s = CAM_SCALE

        def sc(p):
            return [(float(a) * s + 0.5 * (s - 1), float(b) * s + 0.5 * (s - 1)) for a, b in p]
        # GT footprints (blue), non-occluded
        gb = self.gt_boxes(raw)
        for corners, occ in (gb or []):
            if occ > 0.5 or not (3.0 < corners[:, 0].mean() < 80.0):
                continue
            for poly in self.cam_polys(corners):
                d.line(sc(poly), fill=AGENT + (220,), width=2)
        if j is not None:
            for corners, pp, nm_ in self.boxes(j, raw):
                if not (3.0 < corners[:, 0].mean() < 80.0):
                    continue
                for pi_, poly in enumerate(self.cam_polys(corners)):
                    d.line(sc(poly), fill=PRED + (int(120 + 135 * min(pp * 2, 1.0)),), width=3)
                    if pi_ == 0 and len(poly):
                        d.text(sc([tuple(poly[0])])[0], "%s %.2f" % (nm_, pp), fill=PRED + (255,))
        # GT future (dashed green, 6 s of logged ego path)
        for poly in self.cam_polys(G.densify(self.gt_future(raw), step=0.5)):
            dashed(d, sc(poly), GT + (255,), 4, dash=16, gap=9)
        if j is not None:
            fan = self.fan_cur(j, raw)
            col = score_colors(self.H["out_sel_score"][j].astype(np.float64))
            order = np.argsort(self.H["out_sel_score"][j])[-5:]        # v2 (PI remark 3): the TOP-5 candidates by out_sel_score only (best drawn last); the full fan stays in the BEV
            for k in order:
                for poly in self.cam_polys(fan[k]):
                    d.line(sc(poly), fill=tuple(int(x) for x in col[k]) + (200,), width=3)
            si = int(self.H["out_sel_idx"][j])
            P = G.densify(self.reframe_to(np.vstack([[0.0, 0.0], self.plan8[j]]), j, raw), step=0.5, include_origin=False)
            for poly in self.cam_polys(P):
                d.line(sc(poly), fill=(0, 0, 0, 230), width=9)
                d.line(sc(poly), fill=SEL + (255,), width=6)
            gp = self.H["out_goal_point_tac"][j].astype(np.float64)
            gpc = self.reframe_to(gp[None], j, raw)
            c, r, v = self.cam.project_ground(gpc)
            if v[0]:
                X, Y = sc([(c[0], r[0])])[0]
                d.ellipse([X - 8, Y - 8, X + 8, Y + 8], outline=GOALC + (255,), width=3)
        img.paste(ov.convert("RGB") if False else Image.alpha_composite(im.convert("RGBA"), ov).convert("RGB"), (x0, y0))
        dd = ImageDraw.Draw(img)
        dd.rectangle([x0 + 6, y0 + 6, x0 + 760, y0 + 28], fill=(0, 0, 0))
        txt(dd, (x0 + 10, y0 + 8), "LEGEND: top-5 of 149 candidates by selection score  SELECTED (orange)  GT future (green dashed)  GT agents (blue)  pred. boxes (amber, NMS 2.5 m + gate 0.2165)", F_XS, FG)
        dd.rectangle([x0 + 6, y0 + 32, x0 + 700, y0 + 52], fill=(0, 0, 0))
        txt(dd, (x0 + 10, y0 + 36), ("plan snapshot: window ws {} ({})".format(int(self.ws[j]), "fresh, age 0 s: no warp" if age == 0 else "held {:.1f} s ago, warped".format(age * D.DT)) if j is not None else "no plan window at this frame (outside the dumped range)")
            + "   |   magenta ring = predicted geometric goal point (tac)", F_XS, DIM)

    # ------------------------------------------------------------------ BEV
    def bm(self, j):
        """the banded map of window j (cached: consecutive frames reuse it)."""
        if j not in self._bm_cache:
            self._bm_cache = {j: BD.BandedMap([self.H[f"mapbanded_logits_{b}"][j] for b in range(3)], [self.H[f"mapbanded_unobs_{b}"][j] for b in range(3)])}
        return self._bm_cache[j]

    def _grid(self, px, w, h, cx0, cy0):
        u, v = np.meshgrid(np.arange(w, dtype=np.float64) + 0.5, np.arange(h, dtype=np.float64) + 0.5)
        return np.stack([((cy0 - v) / px).ravel(), ((cx0 - u) / px).ravel()], 1)      # current-ego metres of each pixel centre (x fwd up, y left)

    def _band_img(self, j, raw, px, w, h, cx0, cy0, age):
        """v3: the banded head drawn at its NATIVE cells (nearest cell per pixel, no smoothing).  age 0: no warp (pixel -> ego metres -> cell); age > 0: the held snapshot is inverse-warped with the logged poses."""
        pts = self._grid(px, w, h, cx0, cy0)
        ps = pts if age == 0 else D.reframe(pts, self.raw_poses[raw], self.pose_of_window(j))
        bm = self.bm(j)
        rgb, valid, band = bm.rgb(ps, R8.MAP_COL, PANEL)
        return Image.fromarray(np.clip(rgb, 0, 255).reshape(h, w, 3).astype(np.uint8)), valid.reshape(h, w), bm

    def _gt_img(self, raw, px, w, h, cx0, cy0):
        """the GT map (0.5 m cells, [9, 200, 120] class fractions) sampled nearest-cell on the same pixel grid / scale as the pred panel."""
        pts = self._grid(px, w, h, cx0, cy0)
        r, c = np.floor(pts[:, 0] / 0.5).astype(int), np.floor((pts[:, 1] + 30.0) / 0.5).astype(int)
        ok = (r >= 0) & (r < 200) & (c >= 0) & (c < 120)
        fr = self.map_frac[raw].astype(np.float32) / 255.0
        val = fr[:, np.clip(r, 0, 199), np.clip(c, 0, 119)]
        rgb = np.einsum("cn,ck->nk", val, R8.MAP_COL.astype(np.float32))
        rgb[~ok] = np.asarray(PANEL, np.float32)
        return Image.fromarray(np.clip(rgb, 0, 255).reshape(h, w, 3).astype(np.uint8))

    def _chan_rgb(self, j, raw, px, w, h, cx0, cy0, bg=PANEL):
        """predicted map in the CURRENT ego frame by inverse-warping the snapshot's 1 m channels onto the panel's pixel grid."""
        ch = self.H["perc_map_chan_1m"][j].astype(np.float32)           # [5, 100, 60]: drv, drv_sdf, sdw, lane, unobs ; rows x 0..99, cols y -30..+30 (col 0 = RIGHT)
        u, v = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
        xc, yc = (cy0 - v) / px, (cx0 - u) / px                          # current-ego metric coords of each pixel (x fwd up, y left)
        pts = np.stack([xc.ravel(), yc.ravel()], 1)
        ps = D.reframe(pts, self.raw_poses[raw], self.pose_of_window(j))
        # v2: BILINEAR sampling at cell centres (the 1 m grid was sampled nearest-neighbour: 1 m stair-steps = 5 px, a visible judder as the held map scrolls)
        fx, fy = ps[:, 0] - 0.5, ps[:, 1] + 30.0 - 0.5
        ok = (fx >= -0.5) & (fx <= 99.5) & (fy >= -0.5) & (fy <= 59.5)
        x0_, y0_ = np.floor(fx).astype(int), np.floor(fy).astype(int)
        ax, ay = (fx - x0_)[None], (fy - y0_)[None]
        def _g(xi, yi):
            return ch[:, np.clip(xi, 0, 99), np.clip(yi, 0, 59)]
        val = (_g(x0_, y0_) * (1 - ax) * (1 - ay) + _g(x0_ + 1, y0_) * ax * (1 - ay) + _g(x0_, y0_ + 1) * (1 - ax) * ay + _g(x0_ + 1, y0_ + 1) * ax * ay) * ok[None]
        drv, sdw, lane, unobs = val[0], val[2], val[3], val[4]
        base = np.zeros((h * w, 3), np.float32) + np.array(bg, np.float32)
        base[ok] = np.array([34, 36, 42], np.float32)
        a = np.clip(drv, 0, 1)[:, None]
        base = base * (1 - a * 0.85) + np.array([50, 95, 190], np.float32) * a * 0.85
        b = np.clip(sdw, 0, 1)[:, None]
        base = base * (1 - b * 0.55) + np.array([120, 170, 120], np.float32) * b * 0.55          # sidewalk: same green as the GT map's 'walk' class
        c = np.clip(lane, 0, 1)[:, None]
        base = base * (1 - c * 0.7) + np.array([250, 250, 250], np.float32) * c * 0.7
        u_ = np.clip(unobs, 0, 1)[:, None] * ok[:, None]
        base = base * (1 - u_ * 0.55) + np.array([0, 0, 0], np.float32) * u_ * 0.55
        return Image.fromarray(np.clip(base, 0, 255).reshape(h, w, 3).astype(np.uint8)), ok.reshape(h, w)

    def draw_bev(self, img, raw, j, age):
        xg, yg, w, h = BEV_RECT
        canvas = Image.new("RGB", (w, h), PANEL)
        px = 5.2
        cx0, cy0 = w / 2.0, h - 40.0
        bm_ = None
        if j is not None:
            if self.has_banded:
                canvas, _, bm_ = self._band_img(j, raw, px, w, h, cx0, cy0, age)
            else:
                canvas, _ = self._chan_rgb(j, raw, px, w, h, cx0, cy0)
        dd = ImageDraw.Draw(canvas, "RGBA")
        dd.rectangle([0, 0, w - 1, h - 1], outline=EDGE)

        def P(xy):
            return [(cx0 - float(yy) * px, cy0 - float(xx) * px) for xx, yy in np.asarray(xy, np.float64)]
        for r_ in (20, 40, 60, 80):
            dd.arc([cx0 - r_ * px, cy0 - r_ * px, cx0 + r_ * px, cy0 + r_ * px], 215, 325, fill=(255, 255, 255, 40))
            txt(dd, (cx0 + 4, cy0 - r_ * px - 12), f"{r_} m", F_XS, (200, 200, 200, 160))
        if bm_ is not None:                                            # v3: the band seams (near | mid | far), labelled
            for x0_, cell_, nm_ in bm_.seams()[1:]:
                yy_ = cy0 - x0_ * px
                dashed(dd, [(0, yy_), (w, yy_)], (255, 255, 0, 190), 1, dash=6, gap=5)
                dd.rectangle([w - 176, yy_ - 14, w - 2, yy_ - 1], fill=(0, 0, 0, 150))
                txt(dd, (w - 172, yy_ - 13), f"{x0_:.0f} m: {nm_} band, {cell_:g} m cells", F_XS, (255, 255, 120))
            dd.rectangle([w - 176, cy0 - 14, w - 2, cy0 - 1], fill=(0, 0, 0, 150))
            txt(dd, (w - 172, cy0 - 13), f"0 m: near band, {bm_.geom[0].cell:g} m cells", F_XS, (255, 255, 120))
            if age > 0:                                                # the held snapshot's finite footprint, rotated by the turn since the snapshot
                fp = self.reframe_to(np.array([[0, -30], [100, -30], [100, 30], [0, 30], [0, -30]], np.float64), j, raw)
                dd.line(P(fp), fill=(255, 90, 90, 255), width=2)
                dd.rectangle([2, h - 48, 470, h - 35], fill=(0, 0, 0, 190))
                txt(dd, (6, h - 47), "red outline: edge of the held prediction (rotated by the turn since the snapshot)", F_XS, (255, 130, 130))
        if j is not None:
            txt(dd, (cx0, cy0 + 30), "not predicted (x < 0)", F_XS, (170, 170, 170), "mm")
        gb = self.gt_boxes(raw)
        for corners, occ in (gb or []):
            if -5 < corners[:, 0].mean() < 100:
                dd.line(P(corners), fill=AGENT + (255 if occ <= 0.5 else 110,), width=2)
        if j is not None:
            for corners, pp, nm_ in self.boxes(j, raw):
                dd.line(P(corners), fill=PRED + (int(140 + 115 * min(pp * 2, 1.0)),), width=3)
                txt(dd, tuple(P(corners)[0]), "%s %.2f" % (nm_, pp), F_XS, PRED)
            fan = self.fan_cur(j, raw, step=1.0)
            col = score_colors(self.H["out_sel_score"][j].astype(np.float64))
            for k in np.argsort(self.H["out_sel_score"][j]):
                dd.line(P(fan[k]), fill=tuple(int(x) for x in col[k]) + (120,), width=1)
            Pp = G.densify(self.reframe_to(np.vstack([[0.0, 0.0], self.plan8[j]]), j, raw), step=0.6, include_origin=False)
            dd.line(P(Pp), fill=(0, 0, 0, 255), width=7)
            dd.line(P(Pp), fill=SEL + (255,), width=4)
            gp = self.reframe_to(self.H["out_goal_point_tac"][j].astype(np.float64)[None], j, raw)[0]
            X, Y = P([gp])[0]
            dd.ellipse([X - 7, Y - 7, X + 7, Y + 7], outline=GOALC + (255,), width=3)
        dashed(dd, P(G.densify(self.gt_future(raw), step=0.5)), GT + (255,), 3, dash=10, gap=6)
        # ego box (4.6 x 1.9 m)
        ego = np.array([[2.3, 0.95], [2.3, -0.95], [-2.3, -0.95], [-2.3, 0.95], [2.3, 0.95]])
        dd.polygon(P(ego[:4]), fill=(255, 255, 255, 80), outline=(255, 255, 255, 255))
        dd.rectangle([2, 2, w - 3, 36], fill=(0, 0, 0, 170))
        txt(dd, (8, 5), ("BEV: BANDED map head, native cells; GT class colours (dark = unobserved); FULL fan" if self.has_banded else "BEV (current ego frame): predicted map = 1 m channels; blue=drivable white=lane green=sidewalk; FULL candidate fan"), F_XS, FG)
        txt(dd, (8, 20), "boxes GT blue vs pred. amber | orange=selected, green dashed=GT future", F_XS, FG)
        img.paste(canvas, (xg, yg))

    # ------------------------------------------------------------------ maps (row 2)
    def draw_maps(self, img, raw, j, age=0):
        if self.has_banded:
            return self.draw_maps_banded(img, raw, j, age)
        return self.draw_maps_v2(img, raw, j)

    def draw_maps_v2(self, img, raw, j):
        for rect, title in ((PMAP_RECT, "PRED MAP: 1 m channels (map_chan_1m), held; NOT the 10 cm head"), (GMAP_RECT, "GT MAP (SAM3 v3, this frame)")):
            xg, yg, w, h = rect
            canvas = Image.new("RGB", (w, h), PANEL)
            dd = ImageDraw.Draw(canvas, "RGBA")
            px = 4.4
            cx0, cy0 = w / 2.0, h - 22.0
            if rect is PMAP_RECT:
                if j is not None:
                    canvas, _ = self._chan_rgb(j, raw, px, w, h, cx0, cy0)
                    dd = ImageDraw.Draw(canvas, "RGBA")
                else:
                    txt(dd, (w / 2, h / 2), "no plan window", F_N, DIM, "mm")
            else:
                if self.map_frac is None:
                    txt(dd, (w / 2, h / 2), "no GT map for this clip", F_N, DIM, "mm")
                else:
                    fr = self.map_frac[raw].astype(np.float64) / 255.0
                    rgb = np.einsum("cxy,ck->xyk", fr, R8.MAP_COL)[::-1, ::-1]      # rows x 100..0 (top->bottom), cols y +30..-30 (left->right)
                    im = Image.fromarray(np.clip(rgb, 0, 255).astype(np.uint8)).resize((int(60 * px), int(100 * px)), Image.NEAREST)
                    canvas.paste(im, (int(cx0 - 30 * px), int(cy0 - 100 * px)))
            dd.rectangle([0, 0, w - 1, h - 1], outline=EDGE)
            ego = [(cx0 - y_ * px, cy0 - x_ * px) for x_, y_ in ((2.3, .95), (2.3, -.95), (-2.3, -.95), (-2.3, .95))]
            dd.polygon(ego, outline=(255, 255, 255, 255))
            txt(dd, (6, 5), title, F_S, FG)
            img.paste(canvas, (xg, yg))

    def draw_maps_banded(self, img, raw, j, age):
        """v3 (PI remark 3): pred (banded head, native cells) and GT side by side at the SAME scale: crop x 0-44 m, y +-15 m, 10 px/m (a 0.1 m cell is 1 px); the band seams are drawn and labelled."""
        px = 10.0
        bm_ = self.bm(j) if j is not None else None
        seams = [(g.x0, g.cell, g.name) for g in bm_.geom] if bm_ is not None else [(0.0, 0.1, "near"), (20.0, 0.25, "mid"), (40.0, 0.5, "far")]
        for rect, kind in ((PMAP_RECT, "pred"), (GMAP_RECT, "gt")):
            xg, yg, w, h = rect
            cx0, cy0 = w / 2.0, h - 22.0
            canvas = Image.new("RGB", (w, h), PANEL)
            if kind == "pred" and j is not None:
                canvas, _, _ = self._band_img(j, raw, px, w, h, cx0, cy0, age)
            elif kind == "gt" and self.map_frac is not None:
                canvas = self._gt_img(raw, px, w, h, cx0, cy0)
            dd = ImageDraw.Draw(canvas, "RGBA")
            for x0_, cell_, nm_ in seams:
                yy_ = cy0 - x0_ * px
                if x0_ > 0:
                    dashed(dd, [(0, yy_), (w, yy_)], (255, 255, 0, 200), 1, dash=6, gap=5)
                dd.rectangle([w - 132, yy_ - 14, w - 2, yy_ - 1], fill=(0, 0, 0, 150))
                txt(dd, (w - 128, yy_ - 13), f"{x0_:.0f} m: {nm_} {cell_:g} m", F_XS, (255, 255, 120))
            dd.rectangle([0, cy0, w, h], fill=(16, 16, 20, 235))
            txt(dd, (w / 2, cy0 + 11), "not predicted (x < 0)" if kind == "pred" else "no GT (x < 0)", F_XS, (170, 170, 170), "mm")
            if kind == "pred" and j is None:
                txt(dd, (w / 2, h / 2), "no plan window", F_N, DIM, "mm")
            if kind == "gt" and self.map_frac is None:
                txt(dd, (w / 2, h / 2), "no GT map for this clip", F_N, DIM, "mm")
            dd.rectangle([0, 0, w - 1, h - 1], outline=EDGE)
            ego = [(cx0 - y_ * px, cy0 - x_ * px) for x_, y_ in ((2.3, .95), (2.3, -.95), (-2.3, -.95), (-2.3, .95))]
            dd.polygon(ego, outline=(255, 255, 255, 255))
            dd.rectangle([0, 0, w - 1, 33], fill=(0, 0, 0, 190))
            txt(dd, (5, 3), "PRED MAP: banded head, native cells" if kind == "pred" else "GT MAP (SAM3 v3 file, 0.5 m cells)", F_S, FG)
            txt(dd, (5, 19), "crop x 0-44 m, y +-15 m, 10 px/m" if kind == "pred" else "only per-frame GT; same crop + scale", F_XS, DIM)
            img.paste(canvas, (xg, yg))

    # ------------------------------------------------------------------ tactical
    def _feed_prov(self, j):
        fr = int(self.H["feed_ref"][j]) if "feed_ref" in self.H else None
        known = bool(self.H["r8_nav_known"][j])
        base = {None: "pf battery sidecar (E3 read window)", 2: "pf battery sidecar + independent v9", 1: "independent v9 lookup only (not a battery window)"}[fr]
        return base + ("" if known else "  | NO v9 args on this row")

    def draw_tactical(self, img, raw, j, age):
        xg, yg, w, h = TAC_RECT
        canvas = Image.new("RGB", (w, h), PANEL)
        dd = ImageDraw.Draw(canvas, "RGBA")
        dd.rectangle([0, 0, w - 1, h - 1], outline=EDGE)
        txt(dd, (10, 5), "TACTICAL HEAD  (v6 behaviour decoder, held snapshot)", F_H)
        if j is None:
            txt(dd, (w / 2, h / 2), "no plan window at this frame", F_H, DIM, "mm")
            img.paste(canvas, (xg, yg)); return
        T, Hh, t = self.T, self.H, self.ti[j]

        def bars(x, y, title, names, logits, gt_idx):
            pr = D.softmax(np.asarray(logits, np.float64)); am = int(pr.argmax())
            gtn = "unlabelled" if gt_idx < 0 else names[gt_idx]
            ok = "" if gt_idx < 0 else ("  OK" if am == gt_idx else "  MISS")
            txt(dd, (x, y), f"{title}: {names[am]}", F_N, FG)
            txt(dd, (x, y + 17), f"GT {gtn}{ok}", F_S, (FG if gt_idx < 0 else (GOOD if am == gt_idx else BAD)))
            for k, nm in enumerate(names):
                yy = y + 38 + k * 15
                txt(dd, (x + 2, yy), nm, F_SM, FG if k == am else DIM)
                bx = x + 150
                dd.rectangle([bx, yy + 1, bx + 130, yy + 12], outline=EDGE)
                dd.rectangle([bx, yy + 1, bx + int(130 * pr[k]), yy + 12], fill=(SEL if k == am else (110, 74, 20)))
                txt(dd, (bx + 134, yy), f"{100 * pr[k]:3.0f}%", F_SM, DIM)
                if k == gt_idx:
                    dd.polygon([(bx - 12, yy + 1), (bx - 12, yy + 12), (bx - 3, yy + 6)], fill=GT)
        bars(8, 32, "LAT", LAT_N, Hh["out_tacv6_lat_logits"][j], int(T["lat_label"][t]))
        bars(350, 32, "LON", LON_N, Hh["out_tacv6_lon_logits"][j], int(T["lon_label"][t]))
        # goal tokens: confidences (sigmoid-style) of the 22 tactical goal tokens, top 6
        gc = 1.0 / (1.0 + np.exp(-Hh["out_tacv6_goal_logits"][j].astype(np.float64)))       # multi-label sigmoid of the 22 goal logits
        top = np.argsort(-gc)[:6]
        y = 196
        txt(dd, (10, y), "GOAL TOKENS (sigmoid of tacv6_goal_logits, top 6 of 22)   GT goal tokens not joined (gap)", F_S, FG)
        for r_, k in enumerate(top):
            yy = y + 20 + r_ * 15
            txt(dd, (14, yy), self.goal_names[k], F_SM, FG if r_ == 0 else DIM)
            bx = 250
            dd.rectangle([bx, yy + 1, bx + 250, yy + 12], outline=EDGE)
            dd.rectangle([bx, yy + 1, bx + int(250 * float(np.clip(gc[k], 0, 1))), yy + 12], fill=(SEL if r_ == 0 else (110, 74, 20)))
            txt(dd, (bx + 256, yy), f"{gc[k]:.2f}", F_SM, DIM)
        y = 316
        nav_fed, nav_clip = FEED.label(int(Hh["nav_cmd_fed"][j]), int(Hh["nav_cmd_clip"][j]), bool(Hh["r8_nav_known"][j]), FEED.NAV_FEED_PF)
        gp = Hh["out_goal_point_tac"][j].astype(np.float64)
        rows = [("NAV FED (this frame)", nav_fed), ("clip nav (not fed)", nav_clip),
                ("tac goal point (ego t0)", f"x {gp[0]:6.1f} m   y {gp[1]:5.1f} m   (magenta ring)"),
                ("STRATEGIC", "off (--no-strategic; PAUSED family, not a pass)"),
                ("nav row provenance", self._feed_prov(j)),
                ("selected cand. / score", f"#{int(Hh['out_sel_idx'][j])} of 149   score {float(Hh['out_sel_score'][j][int(Hh['out_sel_idx'][j])]):+.2f}  (max {float(Hh['out_sel_score'][j].max()):+.2f})")]
        for k, (a, b) in enumerate(rows):
            txt(dd, (14, y + k * 17), a, F_SM, DIM); txt(dd, (214, y + k * 17), b, F_SM, FG)
        txt(dd, (10, h - 34), "bars = softmax of tacv6_lat/lon_logits (CPU re-forward); green triangle = GT label (v8 eval labels)", F_XS, DIM)
        txt(dd, (10, h - 18), "Tier: open loop (per-window inference). Labels derived offline; inference = camera + fed nav", F_XS, DIM)
        img.paste(canvas, (xg, yg))

    # ------------------------------------------------------------------ HUD
    def draw_hud(self, img, raw, j, age):
        xg, yg, w, h = HUD_RECT
        canvas = Image.new("RGB", (w, h), PANEL)
        dd = ImageDraw.Draw(canvas, "RGBA")
        dd.rectangle([0, 0, w - 1, h - 1], outline=EDGE)
        t_s = raw * D.DT
        v = float(self.raw_poses[raw, 3])
        rows = [("checkpoint", CKPT_ID), ("episode", f"eval139 clip index {self.ci}   frame {raw}/{self.R - 1}   t = {t_s:5.1f} s"),
                ("speed (logged)", f"{v:5.1f} m/s = {3.6 * v:4.0f} km/h")]
        if j is not None:
            t = self.ti[j]
            vm = float(self.T["v_max_ms"][t])
            rows += [("model target speed", f"{self.tgt_speed[j]:5.1f} m/s  (selected plan, mean speed 0-1 s)"),
                     ("fed ceiling (road type)", f"{vm:5.1f} m/s = {3.6 * vm:4.0f} km/h"),
                     ("sel. path error ADE 0.5-2 s", f"{self.ade2[j]:5.2f} m   (window ws {int(self.ws[j])}, held)"),
                     ("sel. path error ADE 0.5-6 s", ("n/a (GT does not cover 6 s)" if not np.isfinite(self.ade6[j]) else f"{self.ade6[j]:5.2f} m")),
                     ("error @ 2 s / 6 s", f"{self.err_slot[j, 3]:5.2f} m / " + ("n/a (GT ends)" if not np.isfinite(self.err_slot[j, 7]) else f"{self.err_slot[j, 7]:5.2f} m"))]
            # per-frame pose error of the held plan against the car's actual pose (tracking residual at the current time)
            if age > 0:
                P = np.vstack([[0.0, 0.0], self.plan8[j]]); ts = np.concatenate([[0.0], D.SLOT_S8])
                a_s = age * D.DT
                pp = np.array([np.interp(a_s, ts, P[:, 0]), np.interp(a_s, ts, P[:, 1])])
                actual = D.to_ego(self.raw_poses[raw:raw + 1, :2], self.pose_of_window(j))[0]
                rows.append(("plan vs actual now", f"{float(np.linalg.norm(pp - actual)):5.2f} m  (plan pos at +{a_s:.1f} s vs logged pose)"))
            else:
                rows.append(("plan vs actual now", "0.00 m (fresh snapshot, age 0)"))
        else:
            rows += [("model target speed", "n/a (no plan window)")]
        for k, (a, b) in enumerate(rows):
            yy = 8 + k * 19
            txt(dd, (10, yy), a, F_SM, DIM); txt(dd, (232, yy), b, F_SM, FG)
        # plot: logged speed, plan-implied speed at windows, ADE@2s steps; cursor
        py0 = 8 + 10 * 19 + 10
        ph = h - py0 - 98
        pw = w - 70
        x0p = 52
        dd.rectangle([x0p, py0, x0p + pw, py0 + ph], outline=EDGE)
        tmax = (self.R - 1) * D.DT
        vmax = max(12.0, float(np.nanmax(self.raw_poses[:, 3])) * 1.1)

        def X(tt): return x0p + pw * tt / tmax

        def Y(vv): return py0 + ph * (1 - vv / vmax)
        ts = np.arange(self.R) * D.DT
        dd.line([(X(a), Y(b)) for a, b in zip(ts, self.raw_poses[:, 3])], fill=GT + (255,), width=2)
        for jj in range(self.n):
            tt = (int(self.ws[jj]) + D.K) * D.DT
            dd.ellipse([X(tt) - 3, Y(self.tgt_speed[jj]) - 3, X(tt) + 3, Y(self.tgt_speed[jj]) + 3], fill=SEL + (255,))
        xc = X(t_s)
        dd.line([(xc, py0), (xc, py0 + ph)], fill=(255, 255, 255, 200), width=1)
        txt(dd, (6, py0 + ph / 2 - 6), "m/s", F_XS, DIM)
        txt(dd, (x0p + 4, py0 + 3), "speed: logged (green)   model target (orange dots)", F_XS, FG)
        # ADE strip
        sy0 = py0 + ph + 16
        sh = 40
        dd.rectangle([x0p, sy0, x0p + pw, sy0 + sh], outline=EDGE)
        amax = max(1.0, float(np.nanmax(self.ade2)) * 1.1)
        for jj in range(self.n):
            tt0 = (int(self.ws[jj]) + D.K) * D.DT
            xx = X(tt0)
            hh = sh * float(np.nan_to_num(self.ade2[jj])) / amax
            dd.rectangle([xx, sy0 + sh - hh, xx + max(1.0, pw * self.win_dt / tmax), sy0 + sh], fill=(SEL if jj == j else (120, 80, 20)) + (255,))
        dd.line([(xc, sy0), (xc, sy0 + sh)], fill=(255, 255, 255, 200), width=1)
        txt(dd, (6, sy0 + 12), "ADE", F_XS, DIM)
        txt(dd, (x0p + 4, sy0 - 12), f"selected-path ADE 0.5-2 s per snapshot (scale 0..{amax:.1f} m); episode mean {float(np.nanmean(self.ade2)):.2f} m", F_XS, FG)
        txt(dd, (10, h - 20), "TIER: open-loop, logged frames - not closed-loop driving", F_XS, (255, 200, 120))
        img.paste(canvas, (xg, yg))

    def draw_title(self, img, raw, role=""):
        dd = ImageDraw.Draw(img)
        dd.rectangle([0, 0, W, TITLE_H], fill=(8, 10, 14))
        txt(dd, (12, 6), f"refcv9 E3 (K2DC02)  -  eval139 episode {self.ci} {role}   t = {raw * D.DT:5.1f} s", F_TITLE if False else R8.F_TITLE, FG)
        dd.rectangle([1000, 8, W - 10, TITLE_H - 8], fill=(120, 60, 0))
        txt(dd, (1010, TITLE_H / 2), "OPEN-LOOP, logged frames - not closed-loop driving", F_H, (255, 235, 200), "lm")

    def render(self, raw, role=""):
        img = Image.new("RGB", (W, H), BG)
        j, age = self.held(raw)
        self.draw_title(img, raw, role)
        self.draw_camera(img, raw, j, age)
        self.draw_bev(img, raw, j, age)
        self.draw_tactical(img, raw, j, age)
        self.draw_maps(img, raw, j, age)
        self.draw_hud(img, raw, j, age)
        return img


def render_episode(bank, ci, out, heads_dir, role="", box_thr=0.266, max_frames=None, still=None, png=None, crf=18, fps=10, roll_dir=None):
    t0 = time.time()
    ep = Episode9(bank, ci, heads_dir, box_thr, roll_dir=roll_dir)
    if still is not None:
        ep.render(int(still), role).save(png)
        return {"png": png, "controls": ep.ctl}
    nfr = ep.R if max_frames is None else min(ep.R, int(max_frames))
    pr = R8.open_ffmpeg(out, fps, crf)
    for raw in range(nfr):
        pr.stdin.write(np.asarray(ep.render(raw, role), np.uint8).tobytes())
        if raw % 50 == 0:
            print(f"  ep{ci} frame {raw}/{nfr} {time.time() - t0:.0f}s", flush=True)
    pr.stdin.close()
    if pr.wait() != 0:
        raise SystemExit("ffmpeg failed")
    return {"ep": int(ci), "out": out, "frames": nfr, "seconds": nfr / fps, "wall_s": round(time.time() - t0, 1), "windows": ep.n, "map_gt": ep.map_frac is not None,
            "controls": ep.ctl, "box_p_thr": box_thr, "ade2_mean_m": float(np.nanmean(ep.ade2)), "tier": TIER}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episode", type=int, required=True)
    ap.add_argument("--heads-dir", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--role", default="")
    ap.add_argument("--still", type=int, default=None)
    ap.add_argument("--png", default=None)
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--box-p-thr", type=float, default=0.266)
    ap.add_argument("--crf", type=int, default=18)
    ap.add_argument("--roll-dir", default=None, help="v3: <heads_v3>/ep<N>/roll (decisions.npz + extras.npz of the per-frame dump)")
    a = ap.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    res = render_episode(D9.R9Bank(), a.episode, a.out, a.heads_dir, a.role, a.box_p_thr, a.max_frames, a.still, a.png, a.crf, roll_dir=a.roll_dir)
    print(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()
