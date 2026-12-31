"""plumb_rh.py -- item 5: the end-to-end read on REAL dumps with RH standing in for both arms (D9K = D3K = RH): every primary and family cell must read exactly 0 difference, NOT-SEPARATED.
No rollout, no model.  RUN ONLY WITH FREE COMMIT >= 12 GB (the engines import torch; hierrep_read).  NOT YET RUN (pass 2 hand-back: commit was 1.7 to 2.9 GB).
Steps: (1) AM3 input check (full re-hash, ~2 min), (2) copies of the RH view under the three kinds into work/plumb (re-creatable, deleted at the end), (3) the aged read (l3_aged.aged_read),
(4) the fresh read with the frozen readers (l3_read.py frozen --run), (5) assertions.  Writes plumb_result.json.
Usage: python plumb_rh.py [--keep]"""
import json
import os
import shutil
import subprocess
import sys

sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
sys.path.insert(0, HERE)
import l3_aged as AG  # noqa: E402
import l3_read_common as C  # noqa: E402

W = HERE + "/work/plumb"
OUT = HERE                                                                     # where the plumbing writes its results (a test points it elsewhere)


def free_gb():
    r = subprocess.run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_OperatingSystem).FreeVirtualMemory/1MB"], capture_output=True, text=True)
    return float(r.stdout.strip().replace(",", "."))


def main():
    if free_gb() < 12.0:
        print("REFUSED: free commit %.2f GB < 12 GB" % free_gb())
        return 3
    C.require_inputs()                                                       # AM3: re-hash the seven inputs, refuse on any difference
    for k in AG.KINDS:
        if not os.path.isdir(f"{W}/{AG.key(k, 'aged', 0)}"):
            AG.build_rh_view(W, kind=k)
    st = AG.setup(W)
    res = AG.aged_read(st)
    json.dump(AG.conv(res), open(OUT + "/plumb_full.json", "w", encoding="utf-8", newline="\n"), indent=1)   # the whole read, so a failed control can be read
    rows = []
    for grp in ("aged_pairs", "agecost_pairs"):
        for nm, pr in (res[grp] or {}).items():
            if nm in ("aged:D3K_minus_RH", "agecost:D3K", "agecost:D9K", "agecost:RH") and grp == "agecost_pairs":
                continue                                                     # age costs are real (aged - fresh), not zero
            for cell, v in pr["cells"].items():
                rows.append((nm, cell, v["D"], v["verdict"]))
            for f, v in pr["families"].items():
                rows.append((nm, "family:" + f, None, v))
    prim = res["aged_pairs"]["aged:D9K_minus_D3K"] if res["aged_pairs"] else None
    ok = bool(res["ALL_CONTROLS_PASS"] and prim and all(abs(v["D"]) == 0.0 and v["verdict"] == "NOT-SEPARATED" for v in prim["cells"].values())
              and all(v == "NOT-SEPARATED" for v in prim["families"].values()))
    fs = ((res.get("fresh_strategic") or {}).get("pairs") or {}).get("fresh:D9K_minus_D3K")              # AM5: the fresh STRATEGIC pair must read 0 too
    ok_fs = bool(fs and fs["family"] == "NOT-SEPARATED" and all(c.get("D") == 0.0 and c["verdict"] == "NOT-SEPARATED" for c in fs["cells"]))
    ok = bool(ok and ok_fs)
    FZ = OUT + "/work/plumb_read"
    cmd = [C.PY, HERE + "/l3_read.py", "frozen", "--t1-root", W, "--out-dir", FZ, "--run"]
    rc = subprocess.run(cmd).returncode
    # note 3 (2026-11-30): the driver's decide and names steps on the plumbing's own frozen-reader output, so the whole chain runs before any rollout.
    # RH stands in for every arm, so the fresh D9K - D3K pair must read D = 0 and NOT-SEPARATED on every cell, and the names must be LEVER3-NO-GAIN.
    dec, ok_dec, nm, ok_nm = {}, False, None, False
    if rc == 0:
        import glob
        for age in ("fresh", "aged"):
            q3 = sorted(glob.glob(f"{FZ}/q3_{age}/**/RESULT_Q3*.json", recursive=True))
            hw = sorted(glob.glob(f"{FZ}/hw_{age}/**/RESULT_HEADWAY*.json", recursive=True))
            if len(q3) == 1 and len(hw) == 1:
                o = f"{FZ}/DECIDE_{age}.json"
                if subprocess.run([C.PY, "-I", HERE + "/l3_read.py", "decide", "--q3", q3[0], "--hw", hw[0], "--out", o]).returncode == 0:
                    dec[age] = json.load(open(o, encoding="utf-8"))
        fr = ((dec.get("fresh") or {}).get("pairs") or {}).get("fresh:D9K_minus_D3K")
        ok_dec = bool(fr and fr["cells"] and all(v.get("D") == 0.0 and v["verdict"] == "NOT-SEPARATED" for v in fr["cells"].values()))
        if dec.get("fresh"):
            import l3_names as NM
            nm = NM.name(AG.conv(res), dec["fresh"], dec.get("aged"))
            ok_nm = nm["name"] == "LEVER3-NO-GAIN"
    PASS = bool(ok and rc == 0 and ok_dec and ok_nm)
    json.dump({"PASS": PASS, "aged_PASS": ok, "controls_pass": res["ALL_CONTROLS_PASS"], "aged_D9K_minus_D3K": prim, "fresh_strategic_PASS": ok_fs,
               "fresh_strategic_D9K_minus_D3K": None if fs is None else {"family": fs["family"], "cells": fs["cells"]},
               "frozen_readers_rc": rc, "fresh_decide_PASS": ok_dec, "fresh_decide_D9K_minus_D3K": fr if rc == 0 else None, "decide_ages_read": sorted(dec),
               "names_PASS": ok_nm, "names": nm}, open(OUT + "/plumb_result.json", "w"), indent=1, default=str)
    print("aged plumbing PASS" if ok else "aged plumbing FAIL", "| frozen readers rc", rc, "| fresh decide", "PASS" if ok_dec else "FAIL",
          "| names", None if nm is None else nm["name"], "PASS" if ok_nm else "FAIL")
    if "--keep" not in sys.argv and os.path.isdir(W):
        shutil.rmtree(W)
    return 0 if PASS else 1


if __name__ == "__main__":
    sys.exit(main())
