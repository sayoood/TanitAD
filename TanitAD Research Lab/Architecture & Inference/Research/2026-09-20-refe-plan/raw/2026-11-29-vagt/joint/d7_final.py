#!/usr/bin/env python3
"""d7_final.py -- the missing last step of the D7 joint read (H-VTVA-TRK-1): turn CTRL-J-T and the four families into the FINAL sec. 6 outcome.

  finalize --read <READ_JOINT.json> [--csv <harness CSV of J's seam rows>] [--fam-dir <chain output dir, e.g. $OUT/fam>] [--tip <tip export>] [--picks <joint_picks.npz>] --out <READ_D7_FINAL.json>
  cmd      [--out DIR] [--tip DIR]     prints (never runs) the command sequence for J and J-r

finalize recomputes ctrl_t_pass with joint_read.ctrl_j_t (no CSV -> PENDING) and families_ok with vdt_confirm.to_vdt_families + vdt_read.check_families on
vagt_confirm.families_report (STRATEGIC in full, as vdt_confirm does; no fam dir -> PENDING; a subset / rehearsal window -> PENDING, never PASS), then re-runs joint_read.outcome()
with the READ json's stored bars / controls / parents_blocked.  Every input's sha256 goes into the output.  Absent is never PASS."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import joint_read as J  # noqa: E402

ART = "E:/Projects/TanitAD-artifacts/"
TIP = ART + "vdactrk/confirm/tip"
RUN = "F:/vagt_run/joint"
N_FULL = 12146


def _sha(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _vdt():
    """vdt_confirm (which puts vagt_confirm / vdt_read on sys.path and imports them), imported UNMODIFIED."""
    if ART + "vdactrk/confirm" not in sys.path:
        sys.path.insert(0, ART + "vdactrk/confirm")
    import vdt_confirm as VDC
    return VDC


# ===================================================================================================== families
def families_from_dir(fam_dir, tip, *, P=None, reporter=None, second="VTr", n_full=N_FULL) -> dict:
    """{"ok": True|False|None, "rows": [...], ...}.  VT label = J, `second` label = J-r (the chain's labels; vdt_confirm.confirm's mapping)."""
    VDC = _vdt()
    VC, VR = VDC.VC, VDC.VR
    P = P or VC._load_p5c(tip)
    reporter = reporter or VC.families_report
    reps = {a: reporter(fam_dir, a, P) for a in ("VT", second)}
    fv = {a: VDC.to_vdt_families(r, P) for a, r in reps.items()}
    chk = VR.check_families({"VT": fv["VT"][0], "VT-r": fv[second][0]})
    vt = reps["VT"]
    n_win = vt["window"]["n_tokens"]
    rehearsal = bool(vt["families"]["TACTICAL"].get("command_adherence", {}).get("rehearsal"))
    full_pop = bool(n_win == n_full and not rehearsal)
    ok_vt = bool(vt["all_four_present"] and vt["none_worse_on_binding_components"])
    rows = [f"MISSING:{m}" for m in chk.get("missing", [])] + [f"WORSE:VT.{w}" for w in chk.get("separated_worse_VT", [])]
    if not full_pop:
        ok, note = None, f"PENDING: window n_tokens {n_win} != {n_full} or rehearsal={rehearsal} (a subset / smoke run never decides; nothing here is quotable)"
    else:
        ok, note = bool(chk["ok"] and ok_vt), "full population"
    return {"ok": ok, "rows": rows, "note": note, "window_n_tokens": n_win, "check_families": chk, "all_four_present_VT": vt["all_four_present"],
            "none_worse_VT": vt["none_worse_on_binding_components"], "not_binding": {a: fv[a][1] for a in fv}}


# ===================================================================================================== finalize
def _controls_ok(ctl: dict):
    cvals = [v.get("pass") for v in (ctl or {}).values()]
    ok = None if (not cvals or any(v is None for v in cvals)) else all(cvals)
    return False if (cvals and any(v is False for v in cvals)) else ok


def finalize(read_path, out_path, *, csv_path=None, fam_dir=None, tip=TIP, picks_path=None, c1=None, P=None, reporter=None) -> dict:
    rd = json.loads(Path(read_path).read_text(encoding="utf-8"))
    for key in ("bars", "controls", "parents_blocked"):
        if key not in rd:
            raise SystemExit(f"REFUSED: the READ json lacks {key!r} (written by a pre-d7final joint_read cmd_read): re-run `joint_read.py read`")
    inputs = {"read_json": {"path": str(read_path), "sha256": _sha(read_path)}, "amendment": {"path": J.AMENDMENT, "sha256": _sha(J.AMENDMENT)},
              "joint_read.py": {"sha256": _sha(HERE / "joint_read.py")}, "d7_final.py": {"sha256": _sha(__file__)}}
    # ---- CTRL-J-T
    if csv_path is None:
        ct = J.ctrl_j_t(None, None, None)
    else:
        pp = Path(picks_path) if picks_path else Path(read_path).with_name("joint_picks.npz")
        if not pp.is_file():
            raise SystemExit(f"REFUSED: joint_picks.npz not found at {pp} (it is written next to READ_JOINT.json by joint_read read)")
        c1 = c1 or J.load_navtest_c1()
        z = np.load(pp, allow_pickle=False)
        if z["token"].astype(str).tolist() != list(c1.tokens):
            raise SystemExit("REFUSED: joint_picks.npz tokens != the C1 table's tokens")
        ct = J.ctrl_j_t(csv_path, c1, z["J"].astype(int))
        inputs["joint_picks"] = {"path": str(pp), "sha256": _sha(pp)}
        inputs["harness_csv"] = {"path": str(csv_path), "sha256": _sha(csv_path)}
    ctrl_t_pass = ct["pass"]
    # ---- the four families
    fam = None
    if fam_dir is not None:
        fam = families_from_dir(fam_dir, tip, P=P, reporter=reporter)
        fd = Path(fam_dir)
        files = list(fd.rglob("*.json")) + list((fd.parent / "seams").glob("*")) + list((fd.parent / "selq").glob("*"))
        inputs["families_files"] = {str(f.relative_to(fd.parent)).replace("\\", "/"): _sha(f) for f in sorted(files) if f.is_file()}
    families_ok = None if fam is None else fam["ok"]
    controls_ok = rd["controls_ok"] if "controls_ok" in rd else _controls_ok(rd["controls"])
    oc = J.outcome(rd["bars"], controls_ok=controls_ok, parents_blocked=rd["parents_blocked"], ctrl_t=ctrl_t_pass, families=families_ok,
                   families_rows=None if fam is None else fam["rows"])
    final = bool(csv_path and fam_dir and ct.get("full_population") and fam and fam["ok"] is not None)
    res = {"tool": "d7_final/1", "amendment": J.AMENDMENT, "R_star_J": rd.get("R_star_J"), "read_outcome_before": rd.get("outcome"), "outcome": oc,
           "CTRL-J-T": ct, "families": fam, "families_ok": families_ok, "ctrl_t_pass": ctrl_t_pass, "controls_ok": controls_ok, "parents_blocked": rd["parents_blocked"],
           "inputs": inputs, "goal_status": rd.get("goal_status"),
           "evidence": "MEASURED on this run" if final else "PROVISIONAL: CTRL-J-T and / or the families absent or subset (never quotable as final)"}
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(res, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)), encoding="utf-8")
    return res


# ===================================================================================================== cmd (print only)
def cmd_text(out=RUN + "/final", tip=TIP, smoke=50):
    me = ART + "vagt/joint/d7_final.py"
    jr = ART + "vagt/joint/joint_read.py"
    vdc = ART + "vdactrk/confirm/vdt_confirm.py"
    pk = "TanitAD Research Lab/Architecture & Inference/Research/2026-09-20-refe-plan"
    ch = f'"$TIP/{pk}/raw/2026-11-28-datascale/run_fam_chain_ds.sh"'
    return "\n".join([
        f"PYT=C:/Users/Admin/venvs/tanitad/Scripts/python.exe; RUN={RUN}; OUT={out}; TIP={tip}; export CUDA_VISIBLE_DEVICES=-1   # same chain as VDAC-TRK; vdt_confirm.cmd_text step 0 pre-flight applies (free commit >= 5,500 MB, ONE harness process at a time)",
        "# INPUTS THAT EXIST ONLY AFTER THE PARENT DUMPS: VDAC-TRK navtest dump + hc40.npz + hc40_cal.json; VAGT navtest bits dir + HC40 bits + CALIB.json; CALIB_D7.json + its REGISTERED sha256 (register BEFORE the read).",
        "# 1. the joint read (writes $OUT/read/READ_JOINT.json + joint_picks.npz).  Not runnable until the dumps above exist.",
        f"$PYT {jr} read --calib-d7 <CALIB_D7.json> --calib-d7-sha256 <registered sha> --vt-cal <hc40_cal.json> --va-calib <VAGT CALIB.json> --vt-nt <VDAC-TRK navtest dump npz> --va-bits <VAGT navtest bits dir> --out $OUT/read [--controls <CONTROLS_real.json controls>]",
        "# 2. seams: J's picks -> seam rows (picks.npz keys VT = J, VT_r = J-r, as joint_picks.npz exports them).  Needs step 1.",
        f"$PYT {vdc} seams --picks $OUT/read/joint_picks.npz --out $OUT",
        "# 2b. tip export (re-creatable git export; skip if $TIP exists): see vdt_confirm.py cmd step 0b",
        "# 3. harness chain (CPU, hours, UNVERIFIED cost): SMOKE first, then the full run.  Labels: VT = J, VTr = J-r (seams_info.json 'vtr_absent' -> second label VT0).",
        f"SMOKE={smoke} bash {ch} $OUT $TIP VT VTr",
        f"bash {ch} $OUT $TIP VT VTr",
        "# 4. selection quality (TACTICAL, blocking)",
        f"$PYT {vdc} selq --dir $OUT --fam fam --tip $TIP",
        "# 5. the harness CSV of J's seam rows ($OUT/harness_vt.csv; harness_vtr.csv is J-r's) + vdt_confirm's own CTRL-T cross-check.  A *.PARTIAL name = subset: do NOT pass it on.",
        f"$PYT {vdc} confirm --dir $OUT --fam fam --tip $TIP --out $OUT",
        "# 6. FINAL: CTRL-J-T (joint_read.ctrl_j_t on the CSV) + four families (J as VT, J-r as VTr) -> the sec. 6 outcome.",
        f"$PYT {me} finalize --read $OUT/read/READ_JOINT.json --csv $OUT/harness_vt.csv --fam-dir $OUT/fam --tip $TIP --out $OUT/READ_D7_FINAL.json",
        "# 7. delete own temp by literal path when verified: $TIP (git export), $OUT/fam/plans (re-creatable).",
    ])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sp = ap.add_subparsers(dest="cmd", required=True)
    f = sp.add_parser("finalize")
    f.add_argument("--read", required=True)
    f.add_argument("--csv")
    f.add_argument("--fam-dir")
    f.add_argument("--tip", default=TIP)
    f.add_argument("--picks")
    f.add_argument("--out", required=True)
    c = sp.add_parser("cmd")
    c.add_argument("--out", default=RUN + "/final")
    c.add_argument("--tip", default=TIP)
    a = ap.parse_args(argv)
    if a.cmd == "cmd":
        print(cmd_text(a.out, a.tip))
        return 0
    r = finalize(a.read, a.out, csv_path=a.csv, fam_dir=a.fam_dir, tip=a.tip, picks_path=a.picks)
    print("ZZD7_FINAL", r["outcome"]["outcome"], "pending", r["outcome"].get("pending"), r["evidence"][:40])
    return 0


if __name__ == "__main__":
    sys.exit(main())
