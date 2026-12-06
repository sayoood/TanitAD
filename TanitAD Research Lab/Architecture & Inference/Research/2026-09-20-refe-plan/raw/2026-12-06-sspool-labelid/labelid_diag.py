"""MM 2026-12-06: DIAGNOSTIC re-run of CTRL-LABEL-ID (PREREG_SSPOOL sec 6) that also saves the per-proposal arrays it judges.
The control's verdict stands as run (FAIL on EP, report_full425.json); this run only locates the 209 EP mismatches (per token, |d| size).
Wraps ssp_label_id.judge without changing it; same population, same route, same inputs."""
import sys
from pathlib import Path
import numpy as np

SSPREFE = "E:/Projects/TanitAD-artifacts/simscale/build/work/refe"
sys.path.insert(0, SSPREFE)
import ssp_label_id as T  # noqa: E402

OUT = Path("E:/Projects/TanitAD-artifacts/simscale/labelrun/labelid")
_orig = T.judge


def judge_and_save(new, cached, regress=None):
    np.savez_compressed(OUT / "labelid_arrays.npz", **{"new_" + k: v for k, v in new.items()}, **{"cached_" + k: np.asarray(v) for k, v in cached.items()})
    return _orig(new, cached, regress)


T.judge = judge_and_save
sys.exit(T.main(["--l2-index", "E:/Projects/TanitAD-artifacts/level2/build/index_l2/index_l2.csv",
                 "--meta-dir", "F:/vdactrk_trk_hc40/navsim_logs/trainval",
                 "--work", "C:/Users/Admin/ss_label/labelid_work",
                 "--out", str(OUT / "report_full425_diag.json")]))
