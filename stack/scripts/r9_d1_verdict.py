#!/usr/bin/env python3
"""r9_d1_verdict.py -- the refcv9 D1 EARLY-READ judge (REFCV9_DESIGN 4.4, E3): D1 vs K2 on DEV at inference seeds 0 AND 1.  Pure JSON in, JSON + md out; no GPU.

    python r9_d1_verdict.py --inputs INPUTS.json --out-dir <dir>     # -> D1_VERDICT.json + D1_VERDICT.md   (rc 0 CONTINUE, rc 1 STOP-DIAGNOSE, rc 2 REFUSED)

THE SEALED RULE (``RULE``, verbatim) has THREE clauses and no more; this judge adds none, drops none, softens none:
  (a) MAP    D1's point >= K2's on the map primary ``nf_swedge_prec_lv_5_20``  (higher better; ``r9_e1_eval.py`` single-arm eval JSON ``nearfield.ci.<key>.point``; T0 label level)
  (b) BOX    D1's point >= K2's on box AP@2 m, head output, NO post-hoc NMS (``boxes.ap2m_all.point``; T0)
  (c) S6c    D1's sidewalk rate <= K2's on S6c-DEV (``rate`` of ``s6c_dev.py``'s flat JSON; lower better; T1), at BOTH inference seeds 0 and 1
Ties PASS (the rule says >= / <=).  A clause that is NOT-COMPUTABLE (absent / non-finite) is STOP-DIAGNOSE -- never CONTINUE, never dropped.  STOP-DIAGNOSE names every
failing clause and seed and a ``next_lever`` (Rule Zero: a stop is a waypoint).  D1 is a MONITOR, never a deliverable.

The FOUR FAMILIES (binding programme rule) are REPORTED BESIDE the verdict, row by row (delta = D1 - K2, paired episode-cluster bootstrap over EPISODES, T1, both seeds): they
are NOT a fourth clause.  STRATEGIC is REPORT-ONLY (PI 2026-11-16, strategic switched back on; the pause of 2026-09-19 / ITEM 25 is lifted): supplied rows are read and shown beside the verdict, never a clause; none supplied = NOT-SUPPLIED, never a pass, never omitted (the E2 judge's own reading, r9_e2_verdict.strategic_report).

NO NEW ESTIMATOR: rows are scored / read by ``r9_e2_verdict.row_read`` (taniteval.ci.paired_episode_cluster_bootstrap, B 2000, seed 0, or a precomputed paired record).

REFUSES (rc 2, nothing written): a HOLD or non-DEV input (an eval ``split`` != "dev", a ``windows`` stamp not starting "DEV", a path naming a HOLD split), a missing split / tier
stamp, one file used for both seeds of a planner input (S6c, families), the same file for D1 and K2, an ``estimator`` of overlapping_holdout / jackknife, INPUTS keys outside the
closed set, any bar / threshold / margin passed in INPUTS, seeds other than {0, 1}.

INPUTS.json (closed set)::
    {"schema": "r9d1-inputs-v1", "d1_label": "D1", "k2_label": "K2", "roles": {...}, "not_built": [...], "provenance": {...},
     "seeds": {"0": {"eval_d1": p, "eval_k2": p, "s6c_d1": p|null, "s6c_k2": p|null, "families": p}, "1": {...}}}
``families`` = ``r9_e2_families.py --mode families`` output with A = D1 and B = K2 (so delta = D1 - K2).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r9_e2_verdict as E2                                       # noqa: E402  (the landed E2 judge: loaders and the row scorer are REUSED, not re-invented)

SCHEMA = "r9d1-verdict-v1"
MAP_KEY = E2.MAP_KEY
FAMILIES = E2.FAMILIES
STRATEGIC_NOTE = E2.STRATEGIC_REPORT_ONLY      # was E2.STRATEGIC_PAUSED, which the tip removed (strategic unpaused 2026-11-16)
RULE = ("**D1 early branch** at stable step 30,000 decayed over 6,000 steps, read on DEV: continue iff D1's map primary and box AP@2 m are ≥ K2's and its "
        "sidewalk rate ≤ K2's; else stop the stable phase and diagnose. D1 is a monitor, never a deliverable.")
CLAUSES = (("a", "MAP primary nf_swedge_prec_lv_5_20: D1 >= K2 (point)"), ("b", "box AP@2 m head output no NMS: D1 >= K2 (point)"),
           ("c", "planner sidewalk rate S6c-DEV: D1 <= K2 (point), both inference seeds"))
TIER = {"a": "T0 (label level)", "b": "T0 (label level)", "c": "T1 self-action open loop (S6c-DEV)"}
EST = {"a": "single-arm point (episode-cluster bootstrap in the eval JSON)", "b": "single-arm point (episode-cluster bootstrap in the eval JSON)", "c": "point (S6c off_drivable rate)"}
NEXT = {"a": "stop the stable phase; map-primary lever: M1/M3 representation + w_map share (REFCV9_DESIGN 4.3), diagnose why the decayed D1 lost the map head vs K2, re-read nf_swedge_prec_lv_5_20",
        "b": "stop the stable phase; box lever: B2 perspective aux / B3 quality-aware presence + DN / B4 queries (REFCV9_DESIGN 4.3), diagnose the decayed D1 box head, re-read AP@2 m",
        "c": "stop the stable phase; planner wiring: W-MAP-2 projection / W-BOX tokens + gates (C8), diagnose the sidewalk rate rise, re-read S6c-DEV at both seeds"}
SEED_KEYS = ("eval_d1", "eval_k2", "s6c_d1", "s6c_k2", "families")
TOP_KEYS = {"schema", "d1_label", "k2_label", "seeds", "not_built", "provenance", "roles"}
BAR_WORDS = re.compile(r"bar|thresh|margin|toler|cutoff|floor|alpha|epsilon|eps", re.I)
BAD_EST = re.compile(r"overlapping_holdout|jackknife", re.I)
HOLD_PATH = re.compile(r"(?<![a-z0-9])hold(?![a-z0-9])", re.I)      # applied to a FILE NAME (and a trace's last two components), never to a whole directory tree


def _hold_named(p) -> bool:
    parts = [x for x in str(p).replace("\\", "/").split("/") if x]
    return bool(HOLD_PATH.search(" ".join(parts[-2:]).replace("DEV_HOLD_SPLIT", "")))


class Refused(Exception):
    pass


def _fin(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _read(path):
    """-> (doc, sha256) or (None, None) when the file is absent / unreadable / not JSON."""
    if not path:
        return None, None
    try:
        b = Path(path).read_bytes()
        return json.loads(b.decode("utf-8")), hashlib.sha256(b).hexdigest()
    except (OSError, ValueError, TypeError):
        return None, None


def _scan_estimators(o, where):
    if isinstance(o, dict):
        for k, v in o.items():
            if k == "estimator" and isinstance(v, str) and BAD_EST.search(v):
                raise Refused(f"{where}: estimator {v!r} is overlapping_holdout / jackknife -- not decision-grade")
            _scan_estimators(v, where)
    elif isinstance(o, list):
        for v in o[:5000]:
            _scan_estimators(v, where)


def _stamp(doc, key, prefix, where):
    v = doc.get(key) if isinstance(doc, dict) else None
    if not isinstance(v, str) or not v.strip():
        raise Refused(f"{where}: missing `{key}` stamp")
    if not v.strip().upper().startswith(prefix.upper()):
        raise Refused(f"{where}: `{key}` is {v!r}, expected it to start with {prefix!r}")


def check_inputs_shape(inputs) -> None:
    extra = sorted(set(inputs) - TOP_KEYS)
    if extra:
        hit = [k for k in extra if BAR_WORDS.search(k)]
        raise Refused(("bars / thresholds are not an input of this judge (the rule is sealed in RULE): " + ", ".join(hit)) if hit else f"INPUTS keys outside the closed set: {extra}")
    seeds = inputs.get("seeds")
    if not isinstance(seeds, dict) or set(seeds) != {"0", "1"}:
        raise Refused(f"inference seeds 0 AND 1 are both required, got {sorted(seeds) if isinstance(seeds, dict) else seeds!r}")
    for s, d in seeds.items():
        if not isinstance(d, dict) or set(d) != set(SEED_KEYS):
            ex = sorted(set(d) - set(SEED_KEYS)) if isinstance(d, dict) else ["<not an object>"]
            hit = [k for k in ex if BAR_WORDS.search(k)]
            raise Refused(f"seed {s}: " + (f"bars / thresholds are not an input: {hit}" if hit else f"keys must be exactly {list(SEED_KEYS)}, extra {ex}, missing {sorted(set(SEED_KEYS) - set(d))}"))
    for s, d in seeds.items():
        for k, p in d.items():
            if p is None:
                continue
            if not isinstance(p, str):
                raise Refused(f"seed {s} {k}: path must be a string or null")
            if HOLD_PATH.search(Path(p).name.replace("DEV_HOLD_SPLIT", "")):
                raise Refused(f"seed {s} {k}: the file {p!r} names a HOLD input; D1 reads are DEV only")
        if d["eval_d1"] is not None and d["eval_d1"] == d["eval_k2"]:
            raise Refused(f"seed {s}: eval_d1 and eval_k2 are the same file")
        if d["s6c_d1"] is not None and d["s6c_d1"] == d["s6c_k2"]:
            raise Refused(f"seed {s}: s6c_d1 and s6c_k2 are the same file")
    for k in ("s6c_d1", "s6c_k2", "families"):
        a, b = seeds["0"][k], seeds["1"][k]
        if a is not None and a == b:
            raise Refused(f"one file ({a}) is used for BOTH inference seeds as `{k}`: a planner input is one roll per seed (H-ESTIM-SEED-1)")


def _clause(cid, status, detail, **kw) -> dict:
    return {"id": cid, "name": dict(CLAUSES)[cid], "status": status, "detail": detail, "tier": TIER[cid], "estimator": EST[cid], **kw}


def point_clause(cid, d1, k2, higher_better, where, src) -> dict:
    """D1 >= K2 (higher better) / D1 <= K2 (lower better): TIES PASS.  Absent or non-finite on either arm = NOT-COMPUTABLE."""
    if not (_fin(d1) and _fin(k2)):
        return _clause(cid, "NOT-COMPUTABLE", f"{where}: D1={d1!r} K2={k2!r} (absent / non-finite)", d1=d1, k2=k2, sources=src)
    ok = (d1 >= k2) if higher_better else (d1 <= k2)
    return _clause(cid, "PASS" if ok else "FAIL", f"{where}: D1={d1:.6g} K2={k2:.6g} delta={d1 - k2:+.6g} ({'higher' if higher_better else 'lower'} is better; a tie passes)",
                   d1=d1, k2=k2, delta=d1 - k2, sources=src)


def _s6c_rate(s):
    return s.get("rate") if isinstance(s, dict) and "rate" in s else E2._dig(s, "map_compliance", "S6c", "arms", "BASE", "off_drivable", "rate")


def family_report(doc) -> dict:
    """The four families, REPORTED (not judged).  delta = D1 - K2.  LONGITUDINAL / LATERAL / TACTICAL row by row; STRATEGIC REPORT-ONLY (or NOT-SUPPLIED)."""
    rows = E2._dig(doc, "rows") or {}
    rep = {}
    for fam in FAMILIES:
        fr = rows.get(fam) if isinstance(rows, dict) else None
        if not isinstance(fr, dict) or not fr:
            rep[fam] = {"status": "NOT-COMPUTABLE", "reason": "no rows for this family in the input", "n_rows": 0, "rows": {}}
            continue
        out = {rid: E2.row_read(r) for rid, r in fr.items()}
        ok = [v for v in out.values() if v["ok"]]
        rep[fam] = {"status": "REPORTED" if ok else "NOT-COMPUTABLE", "n_rows": len(out), "n_readable": len(ok),
                    "n_separated_worse": sum(1 for v in ok if v["separated_worse"]), "n_separated_better": sum(1 for v in ok if v["separated_better"]),
                    "n_unreadable": len(out) - len(ok), "rows": out,
                    **({} if ok else {"reason": "no row of this family is readable (undefined / unaligned / no direction)"})}
    rep["STRATEGIC"] = E2.strategic_report(rows.get("STRATEGIC") if isinstance(rows, dict) else None)
    return rep


def judge_seed(seed: str, paths: dict) -> dict:
    ev1, sh1 = _read(paths["eval_d1"])
    ev2, sh2 = _read(paths["eval_k2"])
    s1, ss1 = _read(paths["s6c_d1"])
    s2, ss2 = _read(paths["s6c_k2"])
    fam, shf = _read(paths["families"])
    where = f"seed {seed}"
    for nm, d, want in (("eval_d1", ev1, "T0"), ("eval_k2", ev2, "T0")):
        if d is not None:
            _stamp(d, "tier", want, f"{where} {nm}")
            sp = d.get("split")
            if not isinstance(sp, str) or not sp.strip():
                raise Refused(f"{where} {nm}: missing `split` stamp")
            if sp.strip().lower() != "dev":
                raise Refused(f"{where} {nm}: split is {sp!r}, D1 reads DEV only (HOLD is never read)")
    for nm, d in (("s6c_d1", s1), ("s6c_k2", s2)):
        if d is not None:
            _stamp(d, "tier", "T1", f"{where} {nm}")
            _stamp(d, "split_sha256", "", f"{where} {nm}")
            if not isinstance(d.get("dev_filter"), dict):
                raise Refused(f"{where} {nm}: no `dev_filter` census -- the DEV restriction is unproven")
            if str(d.get("infer_seed")) != seed:
                raise Refused(f"{where} {nm}: records infer_seed={d.get('infer_seed')!r}, it fills the seed {seed} slot (seeds are separate runs)")
            if _hold_named(d.get("trace", "")):
                raise Refused(f"{where} {nm}: the trace {d.get('trace')!r} names a HOLD input")
    if fam is not None:
        _stamp(fam, "tier", "T1", f"{where} families")
        _stamp(fam, "windows", "DEV", f"{where} families")
    for nm, d in (("eval_d1", ev1), ("eval_k2", ev2), ("s6c_d1", s1), ("s6c_k2", s2), ("families", fam)):
        if d is not None:
            _scan_estimators(d, f"{where} {nm}")
    src = lambda *ks: {k: {"path": paths[k], "sha256": {"eval_d1": sh1, "eval_k2": sh2, "s6c_d1": ss1, "s6c_k2": ss2, "families": shf}[k]} for k in ks}      # noqa: E731
    cl = [point_clause("a", E2._dig(ev1, "nearfield", "ci", MAP_KEY, "point"), E2._dig(ev2, "nearfield", "ci", MAP_KEY, "point"), True, "nearfield.ci." + MAP_KEY + ".point",
                       src("eval_d1", "eval_k2")),
          point_clause("b", E2._dig(ev1, "boxes", "ap2m_all", "point"), E2._dig(ev2, "boxes", "ap2m_all", "point"), True, "boxes.ap2m_all.point", src("eval_d1", "eval_k2")),
          point_clause("c", _s6c_rate(s1), _s6c_rate(s2), False, "S6c-DEV sidewalk (off_drivable) rate", src("s6c_d1", "s6c_k2"))]
    return {"clauses": cl, "families": family_report(fam), "families_source": src("families")["families"],
            "n": {"n_windows_boxes": E2._dig(ev1, "n_windows"), "n_clips": E2._dig(ev1, "n_clips"), "n_s6c_d1": (s1 or {}).get("n"), "n_s6c_k2": (s2 or {}).get("n")},
            "identical_inputs": bool(sh1 and sh1 == sh2)}


def build(inputs: dict) -> dict:
    check_inputs_shape(inputs)
    seeds = inputs["seeds"]
    per = {s: judge_seed(s, seeds[s]) for s in ("0", "1")}
    # (a), (b) read per seed; record when both seeds hold the byte-identical file (deterministic perception: not two draws)
    ident = {k: {"path": seeds["0"][k], "same_path_both_seeds": seeds["0"][k] == seeds["1"][k]} for k in ("eval_d1", "eval_k2")}
    clauses = []
    for cid, name in CLAUSES:
        ps = {s: next(c for c in per[s]["clauses"] if c["id"] == cid) for s in ("0", "1")}
        st = [ps[s]["status"] for s in ("0", "1")]
        status = "FAIL" if "FAIL" in st else ("NOT-COMPUTABLE" if "NOT-COMPUTABLE" in st else "PASS")
        clauses.append({"id": cid, "name": name, "status": status, "tier": TIER[cid], "estimator": EST[cid], "per_seed": ps,
                        "seeds_failing": [s for s in ("0", "1") if ps[s]["status"] != "PASS"]})
    bad = [c for c in clauses if c["status"] != "PASS"]
    verdict = "CONTINUE" if not bad else "STOP-DIAGNOSE"
    return {"schema": SCHEMA, "rule": RULE, "verdict": verdict, "role": "D1 is a monitor, never a deliverable",
            "failing_clauses": [{"id": c["id"], "name": c["name"], "status": c["status"], "seeds": c["seeds_failing"], "next_lever": NEXT[c["id"]]} for c in bad],
            "clauses": clauses, "four_families_beside_the_verdict": {s: per[s]["families"] for s in ("0", "1")},
            "families_sources": {s: per[s]["families_source"] for s in ("0", "1")}, "n": {s: per[s]["n"] for s in ("0", "1")},
            "perception_inputs": ident, "split": "dev", "windows": "DEV (eval139 even half, DEV_HOLD_SPLIT.json); HOLD (eval139 odd half) is never read here",
            "labels": inputs.get("d1_label", "D1") + " vs " + inputs.get("k2_label", "K2"), "roles": inputs.get("roles"), "strategic": STRATEGIC_NOTE,
            "caveat": "H-ESTIM-SEED-1: the paired family intervals answer another draw of EPISODES only, not another TRAINING run and not another inference draw; D1 and K2 are ONE training "
                      "run each.  Clauses (a)-(c) are point comparisons by the sealed rule; the families are reported beside them and are not a clause."}


def _fam_lines(rep, fam) -> list:
    r = rep[fam]
    head = f"  * {fam}: {r['status']}" + (f" -- {r['reason']}" if r.get("reason") else f" (rows {r['n_rows']}, separated worse {r.get('n_separated_worse', 0)}, separated better {r.get('n_separated_better', 0)})")
    out = [head]
    for rid, v in r.get("rows", {}).items():
        out.append(f"    - {rid}: " + (f"delta(D1-K2)={v['delta']:+.4g} [{v['lo']:.4g},{v['hi']:.4g}] separated={v['separated']} better={v['better']}" if v["ok"] else f"NOT-COMPUTABLE ({v['why']})"))
    return out


def render_md(v: dict) -> str:
    L = [f"# D1 early-read verdict: {v['verdict']}  ({v['labels']})", "", "RULE (sealed, REFCV9_DESIGN 4.4): " + v["rule"], "",
         "Tier / split: (a),(b) T0 label level, (c) T1 self-action open loop; DEV only.  " + v["windows"], "",
         "| clause | status | tier | estimator | seeds not PASS |", "|---|---|---|---|---|"]
    for c in v["clauses"]:
        L.append(f"| ({c['id']}) {c['name']} | **{c['status']}** | {c['tier']} | {c['estimator']} | {','.join(c['seeds_failing']) or '-'} |")
    for f in v["failing_clauses"]:
        L += ["", f"STOP-DIAGNOSE names clause ({f['id']}) {f['name']} [{f['status']}, seeds {f['seeds']}] -- next lever: {f['next_lever']}"]
    for s in ("0", "1"):
        L += ["", f"## inference seed {s}"]
        for c in v["clauses"]:
            ps = c["per_seed"][s]
            L.append(f"* ({c['id']}) {ps['status']}: {ps['detail']}")
            for k, a in ps.get("sources", {}).items():
                L.append(f"  * source {k}: {a['path']} sha256 {a['sha256']}")
        L.append("* FOUR FAMILIES, reported beside the verdict (NOT a clause; T1, paired episode-cluster bootstrap over EPISODES, delta = D1 - K2):")
        for fam in list(FAMILIES) + ["STRATEGIC"]:
            L += _fam_lines(v["four_families_beside_the_verdict"][s], fam)
        fs = v["families_sources"][s]
        L.append(f"  * families source: {fs['path']} sha256 {fs['sha256']}")
    L += ["", f"STRATEGIC: {v['strategic']}", f"Caveat: {v['caveat']}"]
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--inputs", required=True)
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args(argv)
    inputs, _ = _read(a.inputs)
    if not isinstance(inputs, dict):
        print(f"[r9-d1-verdict] REFUSED: cannot read {a.inputs} as a JSON object", file=sys.stderr)
        return 2
    try:
        v = build(inputs)
    except Refused as e:
        print(f"[r9-d1-verdict] REFUSED: {e}", file=sys.stderr)
        return 2
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "D1_VERDICT.json").write_text(json.dumps(v, indent=1, default=float) + "\n", encoding="utf-8")
    (out / "D1_VERDICT.md").write_text(render_md(v), encoding="utf-8")
    print(f"D1 verdict: {v['verdict']}" + ("" if v["verdict"] == "CONTINUE" else "  failing: " + ", ".join(f"({f['id']}) {f['status']} seeds {f['seeds']}" for f in v["failing_clauses"])))
    return 0 if v["verdict"] == "CONTINUE" else 1


if __name__ == "__main__":
    raise SystemExit(main())
