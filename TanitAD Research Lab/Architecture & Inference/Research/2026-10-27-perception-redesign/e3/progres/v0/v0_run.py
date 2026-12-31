"""v0_run.py -- rung V0 of the SEALED PREREG_R9_PROGRESS_RESIDUAL.  CPU only.

    python -I -X utf8 v0_run.py controls            # IC3 (V0-A reproduces the banked w12 / egofloor documents) -- REFUSES (rc 2, REFUSED.md) on a failure
    python -I -X utf8 v0_run.py cells B C D [E]     # cells (A is run by `controls`); every cell at seeds 0 and 1, never pooled
Instruments imported unchanged from the tip tree: r9_e3_w12.build (W1 / W2), r9e3_readers.run('egofloor') (W5, four families), r9_e3_verdict.row_read /
w12_row_read (the judge's own readers of those documents), taniteval.ci via those.
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, "C:/Users/Admin/pres_work/v0")
import v0_lib as L  # noqa: E402

SEAL = L.seal_check()
import numpy as np  # noqa: E402
import r9_e3_w12 as W12  # noqa: E402
import r9e3_readers as RD  # noqa: E402
import r9_e3_verdict as VD  # noqa: E402

RAW = L.V0 / "raw"
WORK = L.V0 / "work"
RAW.mkdir(exist_ok=True)
WORK.mkdir(exist_ok=True)
SEEDS = (0, 1)


def dump_json(obj, path):
    Path(path).write_text(json.dumps(obj, indent=1, default=float), encoding="utf-8")


# ------------------------------------------------------------------------------------------------------------------ scoring through the sealed readers
def score_w1(a_dir, arm_a, seed, cell):
    doc = W12.build(a_dir, L.R8_S6[seed], seed=seed, split="all", arm_a=arm_a, b_plan_npz=L.R8_PLAN[seed], population="compliant", b_gt_from_a=True, code_dir=str(L.BATTERY_CODE),
                    labels=(f"V0-{cell}", "refcv8+H2cn"))
    dump_json(doc, RAW / f"w12_{cell}_s{seed}.json")
    return doc


def read_w1(doc):
    out = {}
    for key in ("FD", "MD"):
        rr = VD.w12_row_read(doc, key, "lower")
        out[key] = {k: rr.get(k) for k in ("ok", "delta", "lo", "hi", "separated", "separated_better", "separated_worse", "n", "n_episodes", "why")}
        out[key]["rate_cell"] = doc["lon_indicators"][key]["rate_a"]
        out[key]["rate_refcv8_h2cn"] = doc["lon_indicators"][key]["rate_b"]
        out[key]["shift_clock"] = doc["rows"][key]["ci_conservative"].get("shift")
        out[key]["beside_all_windows"] = {"rate_a": doc["lon_indicators"][key + "_all"]["rate_a"], "rate_b": doc["lon_indicators"][key + "_all"]["rate_b"], "n": doc["lon_indicators"][key + "_all"]["n_windows"]}
    return out


def score_w5(a_dir, b_dir, seed, cell):
    doc = RD.run("egofloor", str(a_dir), str(b_dir), seed, str(L.SPLIT))
    dump_json(doc, RAW / f"egofloor_{cell}_s{seed}.json")
    return doc


def read_w5(doc):
    rows = VD._rows_of(doc)
    out = {}
    for rk in VD.FLOOR_ROWS:
        rr = VD.row_read(rows.get(rk), None, f"egofloor.rows.{rk}")
        out[rk] = {k: rr.get(k) for k in ("ok", "delta", "lo", "hi", "separated", "separated_better", "separated_worse", "n", "n_episodes", "why", "better")}
        r = rows.get(rk) or {}
        out[rk]["row_id"] = r.get("row") or r.get("metric") or rk
        out[rk]["a_mean"], out[rk]["b_mean"] = r.get("a_mean"), r.get("b_mean")
    fam = {}
    for f in VD.FAMILIES:
        for rid, r in ((doc.get("all_rows") or {}).get(f) or {}).items():
            if isinstance(r, dict) and "delta" in r:
                rr = VD.row_read(r, None, f"{f}.{rid}")
                fam.setdefault(f, {})[rid] = {k: rr.get(k) for k in ("delta", "lo", "hi", "separated", "separated_better", "separated_worse")} if rr.get("ok") else {"ok": False}
    out["_families_all_rows"] = fam
    return out


# ------------------------------------------------------------------------------------------------------------------ cells
def surface_cache():
    return {(surf, s): L.load_surface(d[s], surf) for surf, d in (("S2", L.S2_DUMP), ("S6", L.S6_DUMP)) for s in SEEDS}


def cell_plan(cell, S, surf):
    kn = list(S["knots"])
    if cell in ("P", "P_ego"):                        # DIAGNOSTIC beside (not a sealed cell): the rebuilt prior path itself
        return (L.prior8_provider(S) if cell == "P" else L.prior8(S))[:, kn]
    sP = L.arc(L.prior8_provider(S) if cell != "C_ego" else L.prior8(S))
    if cell in ("C", "C_ego"):
        s_full = sP
    elif cell == "D":
        s_full = L.arc(L.gt8(S))
    elif cell == "E":
        cf = np.load(RAW / f"crossfit_{surf}.npz")
        s_full = np.array(sP, copy=True)
        s_full[:, kn] = sP[:, kn] + cf["pred"]
    else:
        raise SystemExit(f"cell {cell}")
    return L.emulate(S, s_full)


def run_cells(cells, cache):
    res = {}
    for cell in cells:
        for s in SEEDS:
            t0 = time.time()
            if cell == "B":
                w1 = score_w1(L.S6_DUMP[s], "ha0_ext", s, cell)
                w5 = score_w5(L.FLOOR_DUMP[s], L.FLOOR_DUMP[s], s, cell)
            else:
                d6 = L.write_cell_dump(L.S6_DUMP[s], WORK / f"{cell}_S6_s{s}", cache[("S6", s)], cell_plan(cell, cache[("S6", s)], "S6"))
                d2 = L.write_cell_dump(L.S2_DUMP[s], WORK / f"{cell}_S2_s{s}", cache[("S2", s)], cell_plan(cell, cache[("S2", s)], "S2"))
                w1 = score_w1(d6, "os", s, cell)
                w5 = score_w5(d2, L.FLOOR_DUMP[s], s, cell)
            res[f"{cell}_s{s}"] = {"W1": read_w1(w1), "W5": read_w5(w5), "seconds": round(time.time() - t0, 1)}
            dump_json(res[f"{cell}_s{s}"], RAW / f"cell_{cell}_s{s}.json")
            print(f"[v0] cell {cell} seed {s}: FD {res[f'{cell}_s{s}']['W1']['FD']['delta']:+.4f} [{res[f'{cell}_s{s}']['W1']['FD']['lo']:+.4f},{res[f'{cell}_s{s}']['W1']['FD']['hi']:+.4f}] ade_m {res[f'{cell}_s{s}']['W5']['ade_m']['delta']} ({res[f'{cell}_s{s}']['seconds']} s)", flush=True)
    return res


# ------------------------------------------------------------------------------------------------------------------ IC3: V0-A reproduces the banked documents
INEXACT = []
REL_TOL = 1e-6      # A10: float32 round-off scale; integers / bools / strings / n / separated flags are compared exactly


def num_leaves(a, b, path="", tol=1e-12, bad=None, cnt=None):
    """Compare two JSON trees: every numeric leaf equal within tol, every other leaf equal; keys in `IGNORE` skipped (paths / generation stamps)."""
    bad = [] if bad is None else bad
    cnt = [0] if cnt is None else cnt
    IGN = {"dir", "manifest_sha256", "plan_npz", "plan_npz_sha256", "code_dir", "e3_reader", "generated", "s6_lon_decomp_sha256"}
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k in IGN:
                continue
            if k not in a or k not in b:
                bad.append((path + "/" + k, "key on one side only"))
                continue
            num_leaves(a[k], b[k], path + "/" + k, tol, bad, cnt)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            bad.append((path, f"len {len(a)} vs {len(b)}"))
            return bad, cnt[0]
        for i, (x, y) in enumerate(zip(a, b)):
            num_leaves(x, y, f"{path}[{i}]", tol, bad, cnt)
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        cnt[0] += 1
        if not (a == b or (a != a and b != b)):
            rel = abs(a - b) / max(abs(a), abs(b), 1e-300)
            INEXACT.append((path, rel))
            if not (abs(a - b) <= tol or rel <= REL_TOL):
                bad.append((path, f"{a!r} vs {b!r}"))
    else:
        cnt[0] += 1
        if a != b:
            bad.append((path, f"{str(a)[:80]!r} vs {str(b)[:80]!r}"))
    return bad, cnt[0]


def controls():
    out = {"seal": SEAL, "IC_geom": json.loads((RAW / "ic_geom.json").read_text())}
    fails = []
    # baseline reproduction for W1 (the repo's own --verify-baseline) then V0-A vs banked w12 / egofloor
    for s in SEEDS:
        vb = W12.verify_baseline(L.R8_S6[s], L.R8_PLAN[s], s, banked_json=L.TREE / "FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-10-26-refcv8-ship-r8-h2cn-factored/out_4c/BARS_4C.json", code_dir=str(L.BATTERY_CODE))
        out[f"verify_baseline_s{s}"] = vb if vb is None else {k: vb[k] for k in ("ok", "cells")}
        if vb is not None and not vb["ok"]:
            fails.append(f"verify_baseline s{s}")
        w1 = score_w1(L.S6_DUMP[s], "os", s, "A")
        banked = json.loads((L.BANKED / f"w12_s{s}.json").read_text(encoding="utf-8"))
        bad, n = num_leaves(w1["rows"], banked["rows"])
        bad2, n2 = num_leaves(w1["lon_indicators"], banked["lon_indicators"])
        out[f"IC3_w12_s{s}"] = {"n_not_bit_equal": len(INEXACT), "leaves_compared": n + n2, "mismatches": [list(b) for b in (bad + bad2)[:10]], "n_mismatch": len(bad) + len(bad2), "window_set_sha_equal": w1["window_set_sha256"] == banked["window_set_sha256"],
                                "compliant_mask_sha_equal": w1["compliant_mask_sha256"] == banked["compliant_mask_sha256"], "s6_lon_decomp_sha_equal": w1["definitions"]["s6_lon_decomp_sha256"] == banked["definitions"]["s6_lon_decomp_sha256"],
                                "plan_npz_sha_equal": w1["inputs"]["b"]["plan_npz_sha256"] == banked["inputs"]["b"]["plan_npz_sha256"]}
        if bad or bad2 or not all(out[f"IC3_w12_s{s}"][k] for k in ("window_set_sha_equal", "compliant_mask_sha_equal", "plan_npz_sha_equal")):
            fails.append(f"IC3 w12 s{s}")
        w5 = score_w5(L.S2_DUMP[s], L.FLOOR_DUMP[s], s, "A")
        banked5 = json.loads((L.BANKED / f"egofloor_s{s}.json").read_text(encoding="utf-8"))
        bad, n = num_leaves({k: w5[k] for k in ("rows", "all_rows", "primary_rows", "window_set_sha256", "n_windows_paired", "pairing")}, {k: banked5[k] for k in ("rows", "all_rows", "primary_rows", "window_set_sha256", "n_windows_paired", "pairing")})
        out[f"IC3_egofloor_s{s}"] = {"leaves_compared": n, "n_mismatch": len(bad), "mismatches": [list(b) for b in bad[:10]], "n_not_bit_equal": len(INEXACT), "max_rel_diff_not_bit_equal": max([r for _, r in INEXACT], default=0.0), "not_bit_equal_paths": sorted({p for p, _ in INEXACT})}
        INEXACT.clear()
        if bad:
            fails.append(f"IC3 egofloor s{s}")
    out["failures"] = fails
    dump_json(out, RAW / "controls.json")
    if fails:
        Path(L.V0 / "REFUSED.md").write_text("# V0 REFUSED\n\nFailing identity controls: " + "; ".join(fails) + "\n\nNumbers: raw/controls.json, raw/ic_geom.json. No cell was computed.\n", encoding="utf-8")
        print("[v0] REFUSED:", fails)
        sys.exit(2)
    print("[v0] controls PASS:", {k: (v.get("n_mismatch") if isinstance(v, dict) else v) for k, v in out.items() if k.startswith("IC3")})


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "controls":
        controls()
    elif mode == "cells":
        run_cells(sys.argv[2:], surface_cache())
    else:
        raise SystemExit("controls | cells <B C D E>")
