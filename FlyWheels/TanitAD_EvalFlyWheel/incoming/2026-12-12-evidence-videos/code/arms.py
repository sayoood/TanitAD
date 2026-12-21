"""Arms of the evidence videos (MM 4a3d05 2026-12-12): every plan file and per-token score CSV, all on the B_POD backend except where said."""
import importlib.util
import sys

X = "E:/Projects/TanitAD-artifacts/mm/x2pod/navtest/workspace/r8ns/nt/x2x3/navtest"
XC = "C:/Users/Admin/r10read_dev/a1xc_w/navtest/x4c/navtest/xc"
BARS = "C:/Users/Admin/refcv8_pf/navsim_ckpt/pkg/FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-10-19-refcv8-navsim/code/navsim_bars8.py"
INP = "E:/Projects/TanitAD-artifacts/mm/x2pod/navtest/workspace/r8ns/navtest/inputs/navtest_inputs.json.gz"
H10 = "C:/Users/Admin/r10hread_1220/pull"


def _a(root, tag, arm="R8_LEGAL", s1=True):
    d = {"seam": f"{root}/bridge_navtest/seam_{arm}.npz", "csv": f"{root}/scores_navtest/r8nt_{tag}_{arm}/r8nt_{tag}_{arm}.csv"}
    if s1:
        d["csv_s1"] = f"{root}/scores_navtest/r8nt_{tag}_{arm}_s1/r8nt_{tag}_{arm}_s1.csv"
    return d


ARMS = {
    "A1XC": _a(XC, "xc"),
    "A1": _a(f"{X}/a1", "a1"),
    "A0": _a(f"{X}/a0", "a0"),
    "R8": _a(f"{X}/r8off", "r8off"),
    "A1KNOCK": _a(f"{X}/a1knock", "a1knock"),
    "PRIOR": {"seam": f"{X}/prior/bridge_navtest/seam_PRIOR_ha0p.npz", "csv": f"{X}/floors/scores_navtest/r8nt_pod_PRIOR_ha0p/r8nt_pod_PRIOR_ha0p.csv"},
    # 2026-12-21: R10-H s0 (EMA 21,837) and A1X-C (EMA 21,837), BOTH rolled and scored on Thor -- the pair of D-R10S3H-NAVTEST-READ-1
    "R10H": _a(f"{H10}/h0/navtest/r3h", "r3h"),
    "A1XC_T": _a(f"{H10}/a1xc/xc", "xc"),
}


def load_bars():
    sys.path.insert(0, BARS.rsplit("/", 1)[0])
    spec = importlib.util.spec_from_file_location("navsim_bars8_v", BARS)
    m = importlib.util.module_from_spec(spec)
    sys.modules["navsim_bars8_v"] = m
    spec.loader.exec_module(m)
    return m
