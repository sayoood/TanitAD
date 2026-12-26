#!/usr/bin/env python3
"""oracle_inproc.py -- runs ttc_analyse_f2.py UNMODIFIED, in-process (runpy), against the gate-F2 merged dump, into a scratch OUT dir, and extracts the
`dac_nc_ttc` cells (the module's own `cells` / `gains` / `dtok` globals) mapped to C1's canonical token order.  This is the reference CTRL-J-ORACLE compares to.
ttc_analyse_f2.py sha256 6739c0aadd7afbe4098ec7684e8c19a5bdfa0df0652a11b05df41caa5955dbeb is asserted before running; the script is never edited and
its default OUT dir (ttcveto/mft/) is NEVER used: the outputs go to the scratch dir given."""
import contextlib
import io
import runpy
import sys

import numpy as np

F2_SHA = "6739c0aadd7afbe4098ec7684e8c19a5bdfa0df0652a11b05df41caa5955dbeb"


def inproc_from_f2(c1, merged_dir, scratch_out, script, sha256_file):
    if sha256_file(script) != F2_SHA:
        raise SystemExit("REFUSED: ttc_analyse_f2.py sha256 changed")
    out = str(scratch_out).replace("\\", "/").rstrip("/") + "/"
    if "ttcveto" in out:
        raise SystemExit("REFUSED: scratch out dir must not be under ttcveto/")
    argv0 = sys.argv
    sys.argv = [script, str(merged_dir).replace("\\", "/").rstrip("/") + "/", out]
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            ns = runpy.run_path(script, run_name="__main__")
    finally:
        sys.argv = argv0
    dtok = [str(t) for t in ns["dtok"]]
    ix = c1.align_index(dtok, "oracle dtok")
    res = {}
    for rn in ("agg32", "prog"):
        for v in ("d0m", "a0m"):
            cell = ns["cells"][f"dac_nc_ttc|{rn}|{v}"]
            g = np.empty(c1.N)
            g[ix] = ns["gains"][("dac_nc_ttc", rn, v)]
            res[(rn, v)] = {"pdms_point": float(cell["pdms"]["point"]), "n_switched": int(cell["n_switched"]), "better": int(cell["n_switched_better"]),
                            "worse": int(cell["n_switched_worse"]), "gain": g}
    res["_controls_pass_of_oracle"] = ns["res"]["controls_pass"]
    res["_ship_mean_x100"] = ns["res"]["mean_ship_pdms_x100"]
    return res
