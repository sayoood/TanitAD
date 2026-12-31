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

    def local_episode(self, ci, roll_dir):
        """v3: the same arrays as ``thor_episode`` but from the v3 dump's OWN roll (``<heads_v3>/ep<ci>/roll/{decisions,extras}.npz``, every raw row).  The Thor-banked values are kept as a CONTROL on the windows both share
        (``thor_common`` mask; ``*_thor`` arrays are NaN / -1 elsewhere) and ``ctl_local_vs_thor`` records the equality of GT future, pose, fed nav, labels and v0 on them."""
        roll_dir = Path(roll_dir)
        dec = dict(np.load(roll_dir / "decisions.npz"))
        ex = dict(np.load(roll_dir / "extras.npz"))
        th = self.thor_episode(ci)
        ws = dec["ws"].astype(int)
        n = len(ws)
        fd = FEED.feed_from_decisions(dec, self.feed_mode)
        pos = {int(w): i for i, w in enumerate(th["ws"])}
        common = np.array([int(w) in pos for w in ws])
        ti = np.array([pos.get(int(w), -1) for w in ws])
        T = {"ws": ws, "poses": dec["ep_poses"].astype(np.float64), "pose_last": dec["pose_last"].astype(np.float64),
             "gt_world": dec["gt_future_ext"].astype(np.float64), "gt_valid": dec["gt_future_valid_ext"].astype(bool),
             "nav_fed": fd["nav_cmd_fed"], "nav_clip": fd["nav_cmd_clip"], "r8_nav_known": fd["r8_nav_known"], "r8_nav_fed": fd["r8_nav"],
             "lat_label": ex["lat_v7"].astype(int), "lon_label": ex["lon_v7"].astype(int), "v_max_ms": ex["v_max_ms"].astype(np.float64), "v0": ex["v0"].astype(np.float64),
             "thor_common": common}
        for k, shp, fill in (("plan8_thor", (n, 8, 2), np.nan), ("lat_logits_thor", None, np.nan), ("lon_logits_thor", None, np.nan)):
            src = th[k]
            a = np.full((n,) + src.shape[1:], fill, np.float64)
            a[common] = src[ti[common]]
            T[k] = a
        s = np.full(n, -1, int)
        s[common] = th["sel_idx_thor"][ti[common]]
        T["sel_idx_thor"] = s
        c = common
        ctl = {"n_rows": n, "n_rows_also_in_thor_bank": int(c.sum()),
               "gt_future_max_abs_diff": float(np.abs(T["gt_world"][c] - th["gt_world"][ti[c]]).max()) if c.any() else None,
               "pose_last_max_abs_diff": float(np.abs(T["pose_last"][c] - th["pose_last"][ti[c]]).max()) if c.any() else None,
               "ep_poses_max_abs_diff": float(np.abs(T["poses"] - th["poses"]).max()),
               "nav_fed_equal_thor": bool((T["nav_fed"][c] == th["nav_fed"][ti[c]]).all()) if c.any() else None,
               "r8_nav_max_abs_diff": float(np.abs(T["r8_nav_fed"][c] - th["r8_nav_fed"][ti[c]]).max()) if c.any() else None,
               "labels_equal_thor": bool((T["lat_label"][c] == th["lat_label"][ti[c]]).all() and (T["lon_label"][c] == th["lon_label"][ti[c]]).all()) if c.any() else None,
               "v0_max_abs_diff": float(np.abs(T["v0"][c] - th["v0"][ti[c]]).max()) if c.any() else None}
        T["ctl_local_vs_thor"] = ctl
        return T
