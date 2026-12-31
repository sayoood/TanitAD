#!/usr/bin/env python3
"""stage_inputs.py -- the glue between the forecast TRAINING chain's layout and the forecast DUMP runner's layout (vagt/forecast/build/dump/run_forecast_dump.sh).  CPU, stdlib only.

DEFECT (reported, not patched in place: the runner is READ-ONLY): the dump runner's INPUTS names do not match the chain's outputs.
  runner: $FTRAIN/train_{f0,f1,frep}/{vagt_head.pt,done.json}, $FMARK/ZG_{f0,f1,frep}.DONE, $FARGV/{f0,f1,frep}.json   (FRUN default F:/vagt_forecast_run)
  chain : F:/vagt_fcst_run/train_{s0,s1,rep}/..., F:/vagt_fcst_run/markers/ZG_{s0,s1,rep}.DONE, chain/argv/{s0,s1,rep}.json
`stage` copies the (small) head + done.json + argv into the runner's layout under FRUN and writes the runner's ZG markers ONLY after the chain's own TRAIN/ZG markers exist and the head's sha256 equals done.json's.
Nothing is written under the chain's run dir.
  tau0   writes TAU0.txt (HA-s0's tau*_0) from the VAGT CALIB.json; refuses a CAL-NULL / navtest-not-allowed calibration.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fpost_lib as L  # noqa: E402


def _utc():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def stage(fcst_run, frun, argv_dir, dry=False) -> dict:
    fr, fo = Path(fcst_run), Path(frun)
    out = {}
    for a, b, card in L.ARMS:
        for m in (f"TRAIN_{a}.DONE", f"ZG_{a}.DONE"):
            if not (fr / "markers" / m).is_file():
                raise SystemExit(f"REFUSED: {fr / 'markers' / m} missing (the {card} head is not trained and zero-grad-checked)")
        src = fr / f"train_{a}"
        head, done = src / "vagt_head.pt", src / "done.json"
        if not head.is_file() or not done.is_file():
            raise SystemExit(f"REFUSED: {src}/{{vagt_head.pt,done.json}} missing")
        dj = json.loads(done.read_text(encoding="utf-8"))
        sha = L.sha256_file(head)
        if sha != dj.get("vagt_head_sha256"):
            raise SystemExit(f"REFUSED: {head} sha256 {sha} != done.json vagt_head_sha256 {dj.get('vagt_head_sha256')}")
        av = Path(argv_dir) / f"{a}.json"
        if not av.is_file():
            raise SystemExit(f"REFUSED: registered argv {av} missing")
        dst = fo / "train" / f"train_{b}"
        plan = [(head, dst / "vagt_head.pt"), (done, dst / "done.json"), (av, fo / "inputs" / "argv" / f"{b}.json")]
        for s, d in plan:
            if d.exists() and L.sha256_file(d) != L.sha256_file(s):
                raise SystemExit(f"REFUSED: {d} exists and differs from {s} (a staged copy is never overwritten)")
        if not dry:
            for s, d in plan:
                d.parent.mkdir(parents=True, exist_ok=True)
                if not d.exists():
                    shutil.copyfile(s, d)
            mk = fo / "markers" / f"ZG_{b}.DONE"
            mk.parent.mkdir(parents=True, exist_ok=True)
            if not mk.exists():
                mk.write_text(f"staged from {src} head sha256 {sha} {_utc()}\n")
        out[b] = {"from": str(src), "head_sha256": sha}
    return out


def tau0(calib_path, out_path) -> float:
    c = json.loads(Path(calib_path).read_text(encoding="utf-8"))
    t = c.get("tau_star_0")
    if t is None or str(c.get("hc40_status", "")).startswith("CAL-NULL") or c.get("navtest_allowed") is not True:
        raise SystemExit(f"REFUSED: VAGT CALIB {calib_path}: tau_star_0={t}, status={c.get('hc40_status')}, navtest_allowed={c.get('navtest_allowed')} (card sec 9: the forecast card is read only if VAGT is not CAL-NULL)")
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(repr(float(t)) + "\n")
    return float(t)


def parents(vagt_read, vt_cal) -> list:
    """card sec 9: read iff neither VDAC-TRK nor VAGT ends INVALID or CAL-NULL.  Returns the list of blockers (empty = proceed).  Machine-checkable only: VAGT's READ.json outcome, VT's HT-s0 cal_null / m_star.
    A VDAC-TRK INVALID outcome has no machine-readable file this driver knows: the MM's registration of CALIB_F is the human check."""
    out = []
    ro = json.loads(Path(vagt_read).read_text(encoding="utf-8")).get("outcome", {})
    name = str(ro.get("outcome", "")) if isinstance(ro, dict) else str(ro)
    if "INVALID" in name or "CAL-NULL" in name:
        out.append(f"VAGT read outcome {name!r}")
    h0 = json.loads(Path(vt_cal).read_text(encoding="utf-8"))["heads"].get("HT_s0")
    if h0 is None or h0.get("cal_null") or h0.get("m_star") is None:
        out.append("VDAC-TRK HT-s0 CAL-NULL (no m*_0)")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sp = ap.add_subparsers(dest="cmd", required=True)
    s = sp.add_parser("stage")
    s.add_argument("--fcst-run", default="F:/vagt_fcst_run")
    s.add_argument("--frun", default="F:/vagt_forecast_run")
    s.add_argument("--argv-dir", default=L.FC + "chain/argv")
    s.add_argument("--dry", action="store_true")
    t = sp.add_parser("tau0")
    t.add_argument("--calib", required=True)
    t.add_argument("--out", required=True)
    q = sp.add_parser("parents")
    q.add_argument("--vagt-read", required=True)
    q.add_argument("--vt-cal", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "parents":
        b = parents(a.vagt_read, a.vt_cal)
        print("parents BLOCKED:" if b else "parents ok", "; ".join(b))
        return 3 if b else 0
    if a.cmd == "stage":
        print(json.dumps(stage(a.fcst_run, a.frun, a.argv_dir, a.dry)))
    else:
        print("tau0", tau0(a.calib, a.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
