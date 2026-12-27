"""own_spaces_check.py: the judge of the levels' spaces on made-up errors whose verdict is known beforehand."""
import io, contextlib, json, os, sys
import numpy as np
import space_read as S
O = "/home/nvidia/hact/q/fake"; os.makedirs(O, exist_ok=True); rg = np.random.default_rng(0); N = 400; log = np.array([f"r{i // 8}" for i in range(N)])
z0 = np.load("/home/nvidia/hact/q/reads_T/space_arm.npz"); sh = z0["err"].shape; print("layout of the errors", sh)
def make(path, skill, change, rank, own=True):
    e = np.full((N,) + sh[1:], np.nan)
    for lv in range(3):
        for f, _ in S.M.SEEN_AT[lv]:
            far = 1 + 0.05 * rg.standard_normal(N); e[:, lv, f - 2, 2] = 2 * far                                # nearness to another scene's
            still = 2 * far * change[lv] * (1 + 0.05 * rg.standard_normal(N)); e[:, lv, f - 2, 1] = still; e[:, lv, f - 2, 0] = still * (1 - skill[lv]) * (1 + 0.05 * rg.standard_normal(N))
    np.savez(path, token=np.arange(N), log=log, err=e, rank=np.array(rank, float), width=np.array([96, 64, 32]), own_space=own)
make(O + "/tw.npz", (.4, .4, .4), (.5, .5, .5), (40, 40, 40), False)
def case(name, want, **k):
    make(O + "/ar.npz", **k); g = io.StringIO()
    with contextlib.redirect_stdout(g): S.judge(O + "/ar.npz", O + "/tw.npz", O + "/sp.json")
    line = g.getvalue().strip().splitlines()[-1]; print("ZZFAKE", "ok  " if line.endswith(want) else "MISS", name, "|", line)
G = dict(skill=(.1, .2, .3), change=(.5, .35, .2), rank=(30, 25, 15))
case("healthy, upper levels last longer", "B PASS C PASS", **G); case("strategic level foresees nothing", "B FAIL C PASS", **{**G, "skill": (.1, .2, -.05)})
case("tactical level uses 12 numbers", "B FAIL C PASS", **{**G, "rank": (30, 12, 15)}); case("strategic level never changes", "B FAIL C PASS", **{**G, "change": (.5, .35, .02)}); case("all levels equally abstract", "B PASS C FAIL", **{**G, "change": (.35, .35, .35)})
