# test-only stub package: pinned copies of ci.py / progress.py / lead_metrics.py live beside this file; the REAL repo modules (four_families, ...) are
# reachable too when TANITAD_REPO is set, so one process can import both this pin and REFe's labeller without a package clash.
import os as _os
_r = _os.environ.get("TANITAD_REPO", "")
if _r:
    __path__.append(_os.path.join(_r, "taniteval", "taniteval"))
