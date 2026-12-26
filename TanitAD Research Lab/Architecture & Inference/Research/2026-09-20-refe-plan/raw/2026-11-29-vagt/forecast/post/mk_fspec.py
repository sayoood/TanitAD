#!/usr/bin/env python3
"""mk_fspec.py -- bits-spec writer for the forecast arms.  vagt_check_run.make_spec is hard-wired to HA-s0 / HA-s1 / HA-SHUF, so the forecast arms get their spec JSON from here; the spec FORMAT
(SPEC.json: arms[{name, src: head, head: <dump npz>, tau, mode: fut, mapfree: true}]) is exactly the one `vagt_check_run.py bits` reads, and the driver runs UNCHANGED on it.  No navsim, numpy-free.

  grid   HC40 tau grid of the three heads (card sec 5; run on the READY tokens only: `bits --tokens-file HC40_F_READY.txt`).  Arms  HF-s0@0.10 ... (raw assembled dumps: on a ready token the raw row is the head's row).
  hc40   the HC40 arms at the calibrated operating points, on ALL 3,482 tokens, FINALIZED dumps (fallback rows shifted to act at tau*_0 under the head's single tau*_F, ERRATUM_2 sec 1.2):
         VA-F @ tau*_F0, VA-F-r @ tau*_F1, VA-F-REP @ tau*_FR, VA-F-SHIST (f0s) @ tau*_F0, VA-TRK3 @ tau*_0 (HA-s0's operating point, card sec 4).
  navtest the three navtest arms (VA-F, VA-F-r, VA-F-REP; an arm whose head is CAL-NULL is NOT written = not read).  The driver's require_calib() is satisfied by VAGT's own REGISTERED CALIB.json
         (the only calibration object the unchanged driver knows); the forecast calibration is enforced by post_fcst.sh (CALIB_F_REGISTERED) and re-checked by read_f.py.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fpost_lib as L  # noqa: E402

VAGT_CARD_SHA = "3379186499a17de2f9ee1688ae93ab2f779d88f5ca09866940adbb2e3e001145"
HEAD_ARM = {"f0": "HF-s0", "f1": "HF-s1", "frep": "HF-REP"}


def _arm(name, head, tau, extra=None):
    a = {"name": name, "src": "head", "head": str(head), "tau": float(tau), "mode": "fut", "mapfree": True}
    a.update(extra or {})
    return a


def grid_spec(dump_dir, heads=("f0", "f1", "frep"), grid=L.GRID) -> dict:
    arms = []
    for h in heads:
        arms += [_arm(f"{HEAD_ARM[h]}@{t:.2f}", f"{dump_dir}/hc40__{h}.npz", t) for t in grid]
    return {"set": "hc40", "phase": "F1", "arms": arms, "card_sha256": VAGT_CARD_SHA, "forecast_card_sha256": L.CARD_SHA, "population": "HC40_F_READY (2,247)"}


def _tau(taus, h):
    return taus.get({"f0": "tau_star_F0", "f1": "tau_star_F1", "frep": "tau_star_FR"}[h])


def hc40_spec(fin_dir, taus: dict, tau0: float, raw_dir=None) -> dict:
    """taus = {tau_star_F0, tau_star_F1, tau_star_FR (None = CAL-NULL)}; fin_dir holds hc40__{f0,f1,frep,f0s}__fin.npz and hc40__trk3.npz."""
    if taus.get("tau_star_F0") is None:
        raise SystemExit("REFUSED: no tau*_F0 (CAL-NULL-F): no HC40 phase-2 arms")
    arms = [_arm("VA-F", f"{fin_dir}/hc40__f0__fin.npz", taus["tau_star_F0"])]
    if taus.get("tau_star_F1") is not None:
        arms.append(_arm("VA-F-r", f"{fin_dir}/hc40__f1__fin.npz", taus["tau_star_F1"]))
    if taus.get("tau_star_FR") is not None:
        arms.append(_arm("VA-F-REP", f"{fin_dir}/hc40__frep__fin.npz", taus["tau_star_FR"]))
    arms.append(_arm("VA-F-SHIST", f"{fin_dir}/hc40__f0s__fin.npz", taus["tau_star_F0"]))
    arms.append(_arm("VA-TRK3", f"{raw_dir or fin_dir}/hc40__trk3.npz", tau0))      # trk3 is already at tau*_0 (fallback rows = HA-s0 own): never finalized
    return {"set": "hc40", "phase": "F2", "arms": arms, "card_sha256": VAGT_CARD_SHA, "forecast_card_sha256": L.CARD_SHA, "tau_star_0": float(tau0)}


def navtest_spec(fin_dir, taus: dict, vagt_calib, vagt_calib_sha, calib_f_sha) -> dict:
    if taus.get("tau_star_F0") is None:
        raise SystemExit("REFUSED: no tau*_F0 (CAL-NULL-F): navtest is never read")
    arms = [_arm("VA-F", f"{fin_dir}/navtest__f0__fin.npz", taus["tau_star_F0"])]
    if taus.get("tau_star_F1") is not None:
        arms.append(_arm("VA-F-r", f"{fin_dir}/navtest__f1__fin.npz", taus["tau_star_F1"]))
    if taus.get("tau_star_FR") is not None:
        arms.append(_arm("VA-F-REP", f"{fin_dir}/navtest__frep__fin.npz", taus["tau_star_FR"]))
    return {"set": "navtest", "arms": arms, "calib": str(vagt_calib), "calib_sha256": vagt_calib_sha, "card_sha256": VAGT_CARD_SHA, "forecast_card_sha256": L.CARD_SHA, "calib_f_sha256": calib_f_sha}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sp = ap.add_subparsers(dest="cmd", required=True)
    g = sp.add_parser("grid")
    g.add_argument("--dump-dir", required=True)
    g.add_argument("--out", required=True)
    for n in ("hc40", "navtest"):
        p = sp.add_parser(n)
        p.add_argument("--fin-dir", required=True)
        p.add_argument("--taus", required=True, help="CALIB_F_TAUS.json (hc40) or CALIB_F.json (navtest)")
        p.add_argument("--out", required=True)
        if n == "hc40":
            p.add_argument("--tau0", type=float, required=True)
            p.add_argument("--raw-dir", required=True, help="the runner's assembled dumps dir (hc40__trk3.npz lives there)")
        else:
            p.add_argument("--vagt-calib", required=True)
            p.add_argument("--calib-f-sha256", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "grid":
        spec = grid_spec(a.dump_dir)
    else:
        taus = json.loads(Path(a.taus).read_text(encoding="utf-8"))
        if a.cmd == "hc40":
            spec = hc40_spec(a.fin_dir, taus, a.tau0, a.raw_dir)
        else:
            spec = navtest_spec(a.fin_dir, taus, a.vagt_calib, L.sha256_file(a.vagt_calib), a.calib_f_sha256)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(spec, indent=1), encoding="utf-8")
    print(f"{len(spec['arms'])} arms -> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
