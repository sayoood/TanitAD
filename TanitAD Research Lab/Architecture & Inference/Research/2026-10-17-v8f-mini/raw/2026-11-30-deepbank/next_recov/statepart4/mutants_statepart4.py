"""mutants_statepart4.py -- instrument check beside H-ST-STATEPART-4 (names nothing, does not replace a control).
The pre-registered C3 fixes a_min = a_max = 0, so the LP's position matrix M is multiplied by zero there and is never tested by it.
Here a constant acceleration c = +0.5 m/s^2 (a_min = a_max = c) must reproduce the closed form s_k = v0 t_k + c t_k^2 / 2 (t_k = 0.2 (k+1))
on the first 300 T6 seed-0 aged windows (|diff| <= 1e-6 m), and three mutants must FAIL it:
  M1 position weight (k - j) instead of (k - j + 0.5);  M2 base term v0 k DT instead of v0 (k+1) DT;  M3 speed rows off by one step.
usage: python -I mutants_statepart4.py"""
import json
import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
sys.dont_write_bytecode = True
HERE = "F:/TanitAD-scratch/rollhist/deepbank/next_recov/statepart4"
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
import statepart4 as S4  # noqa: E402

C, NW = 0.5, 300


def run(tag):
    b = S4.block("T6", 0)
    devs, fails = [], 0
    for i in range(NW):
        v0 = float(b["v_own"][i])
        pts, cum = S4.polyline(b["start"][i], b["ref"][i])
        s, u, st = S4.lp_floor(v0, cum[1:], C, C)
        if st != 0:
            fails += 1
            continue
        t = S4.DT * (np.arange(S4.K) + 1)
        devs.append(float(np.abs(s - (v0 * t + 0.5 * C * t * t)).max()))
    mx = max(devs) if devs else float("nan")
    return {"tag": tag, "max_abs_diff_m": mx, "lp_failed": fails, "pass": bool(devs and mx <= 1e-6 and fails == 0)}


def main():
    out = []
    M0, V0, lp0 = S4.M.copy(), S4.V.copy(), S4.lp_floor
    out.append(run("M0 unmutated (must PASS)"))
    for k in range(S4.K):
        for j in range(k + 1):
            S4.M[k, j] = S4.DT * S4.DT * (k - j)
    out.append(run("M1 weight k-j (must FAIL)"))
    S4.M[:] = M0

    def lp_m2(v0, s_ref, a_lo, a_hi):
        s, u, st = lp0(v0, s_ref, a_lo, a_hi)
        return (None if s is None else s - v0 * S4.DT), u, st
    S4.lp_floor = lp_m2
    out.append(run("M2 base v0 k DT (must FAIL)"))
    S4.lp_floor = lp0
    S4.V[:] = np.tril(np.ones((S4.K, S4.K)), -1) * S4.DT + 0.0
    out.append(run("M3 speed rows off by one (names nothing unless speed binds)"))
    S4.V[:] = V0
    verdict = out[0]["pass"] and not out[1]["pass"] and not out[2]["pass"]
    rec = {"check": "constant-acceleration identity of the LP position matrix", "c_m_s2": C, "n_windows": NW, "rows": out,
           "verdict": "PASS (unmutated passes, M1 and M2 fail)" if verdict else "FAIL"}
    with open(HERE + "/MUTANTS_STATEPART4.json", "w", encoding="utf-8", newline="\n") as f:
        json.dump(rec, f, indent=1)
    print(json.dumps(rec, indent=1))
    return 0 if verdict else 1


if __name__ == "__main__":
    sys.exit(main())
