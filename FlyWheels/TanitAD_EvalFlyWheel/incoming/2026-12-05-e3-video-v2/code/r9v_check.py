"""r9v_check.py -- aggregate checks over the heads dumps of the picked episodes (numpy only): fed-nav parity vs the Thor sidecar (discriminating windows), v0 control, selected==fan row,
box-head presence range, map-channel ranges.   python r9v_check.py <heads_root> <picks.json> <out.json>"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import r9v_data as D9  # noqa: E402

def main(root, picks, out):
    B = D9.R9Bank(load_agents=False); res = {"episodes": {}}
    tot = dict(n=0, disc=0, fail=0)
    for p in json.load(open(picks))["picks"]:
        ci = p["ep"]; z = np.load(Path(root) / f"ep{ci}" / f"heads_ep{ci:03d}.npz"); T = B.thor_episode(ci)
        tw = {int(w): i for i, w in enumerate(T["ws"])}; ti = [tw[int(w)] for w in z["ws"]]
        fail = sum(int(z["nav_cmd_fed"][j]) != int(T["nav_fed"][t]) for j, t in enumerate(ti))
        disc = int((T["nav_fed"][ti] != T["nav_clip"][ti]).sum())
        pr = 1 / (1 + np.exp(-z["perc_box_slots_presence_logit"].astype(np.float64)))
        sel = z["out_sel_idx"].astype(int); a = z["out_anchor_traj"]
        res["episodes"][ci] = {"n_windows": len(ti), "nav_fed_mismatch_vs_thor": int(fail), "n_discriminating_windows": disc, "v0_max_abs_diff": float(np.abs(z["v0"] - T["v0"][ti]).max()),
            "selected_eq_fan_row_max_abs_m": float(np.abs(a[np.arange(len(sel)), sel] - z["out_traj"]).max()), "box_presence_max": float(pr.max()), "n_slots_p_ge_0.20_per_window_mean": float((pr >= .2).sum(1).mean()),
            "map_chan_min_max": [float(z["perc_map_chan_1m"].min()), float(z["perc_map_chan_1m"].max())]}
        tot["n"] += len(ti); tot["disc"] += disc; tot["fail"] += int(fail)
    res["aggregate"] = tot; res["status"] = "PASS" if tot["fail"] == 0 and tot["disc"] > 0 else ("INCONCLUSIVE" if tot["fail"] == 0 else "FAIL")
    Path(out).write_text(json.dumps(res, indent=1)); print(json.dumps(res["aggregate"]), res["status"])

if __name__ == "__main__":
    main(*sys.argv[1:4])
