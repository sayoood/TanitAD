"""Join the BLIND model rating of the 40 L-VLM control strips with the key (MM, 2026-12-06). Written BEFORE any mark existed.

Reading rules, fixed in advance (evidence class: MODEL-RATED by a blind Claude Sonnet vision rater -- NOT human ground truth; n = 40, a
convenience sample chosen by the v1 reader; it can move no sealed bar, it only says how far to trust the CoT reference the bars were scored against):
  R1 reference misses exits: among strips with ref_label NEG and vlm_call EXIT, the share the rater marks EXIT_L/EXIT_R (UNSURE excluded from
     the denominator, reported separately). >= 0.5 with n >= 5 => "the CoT reference likely misses real exits; V2's false-call rate is
     overstated and V1's recall against it understated" (direction only, no corrected bar).
  R2 reference false positives: among ref_label POS, the share the rater marks NONE. >= 0.5 with n >= 5 => "the reference holds non-exits".
  R3 rater vs reference, rater vs Qwen: agreement on exit / no-exit (UNSURE excluded) and on side where both say exit.
  Any cell with n < 5 is reported as counts only, with no reading.
Usage: python -I strip_join.py  (prints; writes strip_join_result.json next to this file; marks must already exist and are hashed first).
"""
import hashlib
import json
from collections import Counter
from pathlib import Path

W = Path("C:/Users/Admin/p9vlm_work")
mp = W / "blind_marks.json"
mb = mp.read_bytes()
marks_sha = hashlib.sha256(mb).hexdigest()
marks = {m["strip"]: m for m in json.loads(mb)}
key = json.loads((W / "out/strips_LOCAL_ONLY/KEY_vlm_calls_LOCAL_ONLY.json").read_text(encoding="utf-8"))


def ev_of(name):
    return int(name.split("_e")[1].split(".")[0])


rows = []
for k in key:
    s = next((n for n in marks if ev_of(n) == int(k["event"])), None)
    m = marks.get(s) if s else None
    rows.append(dict(event=k["event"], ref=k["ref_label"], vlm=k["vlm_call"], vside=k["vlm_side"], eside=k["event_side"],
                     mark=(m or {}).get("mark"), conf=(m or {}).get("confidence"), contaminated=(m or {}).get("contaminated")))
assert all(r["mark"] for r in rows), "a strip has no mark"
is_pos = lambda v: str(v).upper() in ("POS", "1", "TRUE", "EXIT")         # noqa: E731
is_exit_call = lambda v: str(v).upper() in ("1", "TRUE", "EXIT", "EXIT_L", "EXIT_R")  # noqa: E731
rx = lambda m: m in ("EXIT_L", "EXIT_R")                                    # noqa: E731
out = {"marks_sha256": marks_sha, "n": len(rows), "evidence_class": "MODEL-RATED (blind Claude Sonnet vision rater), not human GT",
       "composition": Counter(f"ref={'POS' if is_pos(r['ref']) else 'NEG'}|vlm={'EXIT' if is_exit_call(r['vlm']) else 'NO'}" for r in rows),
       "mark_counts": Counter(r["mark"] for r in rows), "contaminated": sum(bool(r["contaminated"]) for r in rows)}


def cell(sel, pred):
    sub = [r for r in rows if sel(r)]
    dec = [r for r in sub if r["mark"] != "UNSURE"]
    k = sum(pred(r) for r in dec)
    return {"n": len(sub), "n_decided": len(dec), "k": k, "share": (round(k / len(dec), 3) if dec else None),
            "unsure": len(sub) - len(dec), "readable": len(dec) >= 5}


out["R1_refNEG_vlmEXIT_rater_exit"] = cell(lambda r: not is_pos(r["ref"]) and is_exit_call(r["vlm"]), lambda r: rx(r["mark"]))
out["R2_refPOS_rater_none"] = cell(lambda r: is_pos(r["ref"]), lambda r: r["mark"] == "NONE")
out["R3_rater_vs_ref_exit_agree"] = cell(lambda r: True, lambda r: rx(r["mark"]) == is_pos(r["ref"]))
out["R3_rater_vs_vlm_exit_agree"] = cell(lambda r: True, lambda r: rx(r["mark"]) == is_exit_call(r["vlm"]))
for name, c in (("R1", out["R1_refNEG_vlmEXIT_rater_exit"]), ("R2", out["R2_refPOS_rater_none"])):
    out[name + "_reading"] = ("n < 5: counts only" if not c["readable"] else
                              ("triggered" if c["share"] is not None and c["share"] >= 0.5 else "not triggered"))
(W / "strip_join_result.json").write_text(json.dumps(out, indent=1, default=dict), encoding="utf-8")
print(json.dumps(out, indent=1, default=dict))
