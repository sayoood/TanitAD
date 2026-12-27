"""own_read.py ARM TWIN: judges card H-HACT2-17 (PREREG_HACT2R.md): every level in a latent space of its own, against the same recipe with one common space. Reading only. One training seed; every interval is a paired bootstrap over recordings, B 2,000.

Reads work2/infer/<ARM>_d.npz and <TWIN>_ds.npz (hact2_read.py look --silent, one camera, all of D), work2/READ_SPACE_<ARM>.json (space_read.py judge)."""
import json
import os
import sys

import numpy as np

H = "/home/nvidia/hact"
CODE = os.environ.get("CODE", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path[:0] = [CODE + "/stack", CODE + "/stack/scripts"]
import hact2_read as R2  # noqa: E402

A, T = sys.argv[1:3]
I, W = os.environ.get("INF", f"{H}/work2/infer"), f"{H}/work2"
f3 = lambda v: "%+.2f [%+.2f, %+.2f]" % tuple(v)


def main():
    q = np.load(f"{W}/pack2_d.npz")
    P = {k: q[k] for k in ("token", "log", "key", "terms", "ddc", "off_cmd", "cmd", "v0", "fan", "log_xy", "log_ok")}
    log, out = P["log"].astype(str), {}
    S = {n: np.load(f"{I}/{f}.npz") for n, f in ((A, f"{A}_d"), (T, f"{T}_ds"))}
    v = {}
    for n, s in S.items():
        assert np.array_equal(s["token"], P["token"]), f"{n}: other scenes"
        for k in ("score", "offO", "offT", "offS"):
            v[n, k] = R2.values(P, s["one_" + k].astype(np.float64).argmax(1))
    full = {k: R2.boot(v[A, "score"][k] - v[T, "score"][k], log, 2000) for k in v[A, "score"]}
    out["score_D"] = {"minus_twin": full, "values": {n: {k: float(np.nanmean(x)) for k, x in v[n, "score"].items()} for n in (A, T)}}
    print(f"== D, {len(log)} scenes: {T} {v[T, 'score']['PDMS'].mean():.2f}, {A} {v[A, 'score']['PDMS'].mean():.2f}")
    for k, x in full.items():
        print(f"   {k}: {f3(x)}{' SEPARATED' if x[1] > 0 or x[2] < 0 else ''}")
    a = full["PDMS"]
    verdict = {"A": "HELPS" if a[1] > 0 else "HOLDS" if a[0] >= -0.2 and a[1] >= -0.5 else "COSTS"}
    out["what_a_level_is_worth"] = {}
    for q in "OTS":
        c = {n: v[n, "score"]["PDMS"] - v[n, "off" + q]["PDMS"] for n in (A, T)}
        r = {A: R2.boot(c[A], log, 2000), T: R2.boot(c[T], log, 2000), "minus_twin": R2.boot(c[A] - c[T], log, 2000)}
        out["what_a_level_is_worth"][q] = r
        print(f"== without the say of {q}: {A} loses {f3(r[A])}, {T} loses {f3(r[T])}, difference {f3(r['minus_twin'])}")
    s = json.load(open(f"{os.environ.get('OUT', W)}/READ_SPACE_{A}.json", encoding="utf-8"))
    out["spaces"] = s
    verdict["B"], verdict["C"] = ("PASS" if s[k] else "FAIL" for k in ("B_no_collapse", "C_upper_levels_keep_what_lasts"))
    verdict["D"] = "PASS" if out["what_a_level_is_worth"]["S"]["minus_twin"][1] > 0 else "FAIL"
    adopt = verdict["B"] == "PASS" and (verdict["A"] == "HELPS" or verdict["A"] == "HOLDS" and verdict["D"] == "PASS")
    out["verdict"] = {**verdict, "ADOPT": adopt}
    json.dump(out, open(f"{os.environ.get('OUT', W)}/READ_OWN_{A}.json", "w", encoding="utf-8"), indent=1, default=float)
    print("ZZOWNREAD " + " ".join(f"{k}:{x}" for k, x in verdict.items()) + f" | ADOPT: {'YES' if adopt else 'NO'}")


if __name__ == "__main__":
    main()
