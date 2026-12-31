"""Writes HF_POOL_KEYS.txt (the three-frame-ready VAGT pool keys, `<log> <token>`, sorted) + its sha256, with the control against
probe/pred_probe_vagtpool.out (the card's sec 0 item 5 numbers).  CPU, read-only on every input.
  python hf_pool_keys.py [--out <dir>] [--no-write]
Control PASS requires: keys 22,582 over 239 logs; p05 18,773; p10 15,957; both 15,571; logs with zero ready 2 (all read from the probe's .out);
and READY (frames AND ego poses) == the probe's three-frame-ready count, and every READY key's frames are frame-index keys of its own log."""
import argparse
import hashlib
import re
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))
import hist_frames as H

PROBE_OUT = f"{H.A}/vagt/forecast/probe/pred_probe_vagtpool.out"
HC40_TOKENS = f"{H.A}/vagt/card/HC40_VAGT_TOKENS.txt"


def parse_probe(path=PROBE_OUT, which="VAGT_train_pool"):
    m = re.search(which + r": logs (\d+) keys (\d+) \| t0-0\.5 (\d+) .*? \| t0-1\.0 (\d+) .*? \| both (\d+) .*? \| logs with 0 ready (\d+)", open(path, encoding="utf-8").read())
    return dict(zip(("logs", "keys", "p05", "p10", "both", "zero_logs"), map(int, m.groups())))


def hc40_ready(idx):
    """HC40 calibration list (3,482 tokens, 40 logs, 27 of them no-DB): the three-frame-ready subset and the control vs the probe's HC40 line."""
    by = {}
    for ln in open(HC40_TOKENS, encoding="utf-8"):
        if ln.strip():
            lg, t = ln.split()
            by.setdefault(lg, []).append(t)
    exp = parse_probe(which="HC40_VAGT_TOKENS")
    res = {"logs": len(by), "keys": 0, "p05": 0, "p10": 0, "both": 0, "zero_logs": 0, "ready": 0, "frames_ready_pose_missing": 0, "nodb_logs": sum(l in idx.nodb for l in by),
           "ego_source": {}}
    ready, probe_ready = [], []
    for lg in sorted(by):
        n_ready = 0
        for t in sorted(by[lg]):
            r = idx.resolve(lg, t)
            m = {s.slot for s in r.slots if isinstance(s, H.Missing) and s.kind == "frame"}
            res["timegap"] = res.get("timegap", 0) + any(isinstance(s, H.Missing) and s.kind == "timegap" for s in r.slots)
            res["keys"] += 1
            res["p05"] += 1 not in m
            res["p10"] += 2 not in m
            res["both"] += (1 not in m) and (2 not in m)
            if (1 not in m) and (2 not in m) and r.ego is None:
                res["frames_ready_pose_missing"] += 1
            if r.frames_ready_probe_rule:
                probe_ready.append((lg, t))
            if r.status == "READY":
                n_ready += 1
                ready.append((lg, t))
                res["ego_source"][r.ego_source] = res["ego_source"].get(r.ego_source, 0) + 1
        res["zero_logs"] += (n_ready == 0)
    res["ready"] = len(ready)
    res["probe_rule_ready"] = len(probe_ready)
    ctrl = {k + "==probe": res[k] == exp[k] for k in ("logs", "keys", "p05", "p10", "both", "zero_logs")}
    ctrl["probe_rule_ready==probe_both"] = res["probe_rule_ready"] == exp["both"]
    return res, exp, ctrl, sorted(ready), sorted(probe_ready)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(Path(H.A) / "vagt/forecast/build"))
    ap.add_argument("--no-write", action="store_true")
    ap.add_argument("--no-hc40", action="store_true")
    a = ap.parse_args(argv)
    import vagt_labels as VL
    idx = H.TrainHistIndex()
    exp = parse_probe()
    res = {"logs": 0, "keys": 0, "p05": 0, "p10": 0, "both": 0, "zero_logs": 0, "ready": 0, "frames_ready_pose_missing": 0}
    ready, bad = [], []
    for lg in H.read_pool_logs():
        toks = sorted(VL.log_tokens(lg))
        res["logs"] += 1
        n_ready = 0
        for t in toks:
            r = idx.resolve(lg, t)
            res["keys"] += 1
            m = {s.slot for s in r.slots if isinstance(s, H.Missing)}
            has05, has10 = 1 not in m, 2 not in m
            res["p05"] += has05
            res["p10"] += has10
            res["both"] += has05 and has10
            if has05 and has10 and r.ego is None:
                res["frames_ready_pose_missing"] += 1
            if r.status == "READY":
                n_ready += 1
                ready.append((lg, t))
                if any(s.key not in idx.idx[lg] for s in r.slots):
                    bad.append((lg, t))
        res["zero_logs"] += (n_ready == 0)
    res["ready"] = len(ready)
    ctrl = {"keys==22582": res["keys"] == 22582, "logs==probe": res["logs"] == exp["logs"], "p05==probe": res["p05"] == exp["p05"], "both==probe": res["both"] == exp["both"], "p10==probe": res["p10"] == exp["p10"],
            "zero_logs==probe": res["zero_logs"] == exp["zero_logs"], "ready==both": res["ready"] == res["both"],
            "keys_are_frame_index_keys": not bad}
    print("resolved:", res, "\nprobe   :", exp)
    for k, v in ctrl.items():
        print(f"CONTROL {k}: {'PASS' if v else 'FAIL'}")
    ok = all(ctrl.values())
    if not ok:
        print("CONTROL FAIL: HF_POOL_KEYS.txt NOT written")
        return 1
    ready.sort()
    body = "".join(f"{lg} {t}\n" for lg, t in ready)
    sha = hashlib.sha256(body.encode("utf-8")).hexdigest()
    print(f"HF_POOL_KEYS: {len(ready)} keys over {len({lg for lg, _ in ready})} logs, sha256 {sha}")
    if not a.no_write:
        out = Path(a.out)
        (out / "HF_POOL_KEYS.txt").write_bytes(body.encode("utf-8"))                 # LF line endings, as hashed
        (out / "HF_POOL_KEYS.sha256").write_text(f"{sha}  HF_POOL_KEYS.txt\n", encoding="utf-8")
    if not a.no_hc40:
        hres, hexp, hctrl, hready, hprobe = hc40_ready(idx)
        print("HC40 resolved:", hres)
        print("HC40 probe   :", hexp)
        for k, v in hctrl.items():
            print(f"CONTROL HC40 {k}: {'PASS' if v else 'FAIL'}")
        if not all(hctrl.values()):
            print("CONTROL FAIL: HC40_F_READY.txt NOT written")
            return 1
        hb = "".join(f"{lg} {t}\n" for lg, t in hready)
        hsha = hashlib.sha256(hb.encode("utf-8")).hexdigest()
        print(f"HC40_F_READY: {len(hready)} keys, sha256 {hsha}")
        if not a.no_write:
            (Path(a.out) / "HC40_F_READY.txt").write_bytes(hb.encode("utf-8"))
            (Path(a.out) / "HC40_F_READY.sha256").write_text(f"{hsha}  HC40_F_READY.txt\n", encoding="utf-8")
            pb = "".join(f"{lg} {t}\n" for lg, t in hprobe)
            psha = hashlib.sha256(pb.encode("utf-8")).hexdigest()
            (Path(a.out) / "HC40_F_PROBE_RULE.txt").write_bytes(pb.encode("utf-8"))
            (Path(a.out) / "HC40_F_PROBE_RULE.sha256").write_text(f"{psha}  HC40_F_PROBE_RULE.txt\n", encoding="utf-8")
            print(f"HC40_F_PROBE_RULE (the card's 2,330): {len(hprobe)} keys, sha256 {psha}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
