"""r9v_data.py -- data layer of the refcv9 (E3) evidence video.  Re-uses r8v_data.EvalBank's frame / extrinsics / GT-agent / GT-map readers, but is built on the PULLED Thor
E3 read dump (``<arch>/E3_R9_pf/{battery_summary.json,dump_s0/}``) instead of the refcv8 battery tree (no panel_s0 / s6 / deploy tables are needed or read)."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r8v_data as D  # noqa: E402
import r8v_feed as FEED  # noqa: E402

ARCH9 = Path(os.environ.get("R9V_ARCH", "C:/Users/Admin/e3video_work/pull"))


class R9Bank(D.EvalBank):
    def __init__(self, arch_root=ARCH9, tree="E3_R9_pf", load_agents=True):
        self.tree = tree
        self.root = Path(arch_root) / tree
        self.feed = FEED.tree_feed(self.root, tree)
        self.feed_mode = self.feed["mode"]
        assert self.feed_mode == FEED.NAV_FEED_PF, f"{tree} is not per-frame fed: {self.feed}"
        self.summary = json.load(open(self.root / "battery_summary.json", encoding="utf-8"))
        self.sha12_by_index = {int(k): v for k, v in self.summary["stages"]["roll_s0"]["extras"]["clip_sha12_by_index"].items()}
        self._v2ep = {}
        for f in os.listdir(D.EVAL_CACHE):
            if f.endswith(".v2ep.pt"):
                self._v2ep[D.sha12_of(f.split(".")[0])] = str(D.EVAL_CACHE / f)
        self._extr = json.load(open(D.EXTR_JSON, encoding="utf-8"))
        self._extr_by_sha = {D.sha12_of(k): v for k, v in self._extr.items()}
        self.ex = np.load(self.root / "dump_s0/refcv6_extras.npz")
        self._ex_key = {(int(c), int(w)): i for i, (c, w) in enumerate(zip(self.ex["clip_index"], self.ex["ws"]))}
        self.agents = None
        if load_agents and D.AGENTS_PKL.exists():
            import pickle
            self.agents = pickle.load(open(D.AGENTS_PKL, "rb"))["agents"]

    def thor_episode(self, ci):
        """The Thor-banked (GPU, seed 0) window arrays of episode ci: decisions + extras rows.  Used for GT, labels, fed nav, v0 and as a CONTROL (never as the drawn plan)."""
        f = f"ep{int(ci):03d}.npz"
        dec = np.load(self.root / "dump_s0/decisions" / f)
        ws = dec["ws"].astype(int)
        rows = [self._ex_key[(int(ci), int(w))] for w in ws]
        ex = self.ex
        fd = FEED.feed_from_decisions(dec, self.feed_mode)
        return {"ws": ws, "poses": dec["ep_poses"].astype(np.float64), "pose_last": dec["pose_last"].astype(np.float64),
                "gt_world": dec["gt_future_ext"].astype(np.float64), "gt_valid": dec["gt_future_valid_ext"].astype(bool),
                "plan8_thor": dec["plan_full_nav_true"].astype(np.float64), "sel_idx_thor": dec["sel_idx_nav_true"].astype(int),
                "nav_fed": fd["nav_cmd_fed"], "nav_clip": fd["nav_cmd_clip"], "r8_nav_known": fd["r8_nav_known"], "r8_nav_fed": fd["r8_nav"],
                "lat_label": ex["lat_v7"][rows].astype(int), "lon_label": ex["lon_v7"][rows].astype(int),
                "lat_logits_thor": ex["nav_true.tacv6_lat_logits"][rows].astype(np.float64), "lon_logits_thor": ex["nav_true.tacv6_lon_logits"][rows].astype(np.float64),
                "v_max_ms": ex["v_max_ms"][rows].astype(np.float64), "v0": ex["v0"][rows].astype(np.float64)}
