"""MM 2026-12-01: are the 24 frames missing at t0-1.0 s the SAME unreleased keyframe images as the 24 missing at t0-0.5 s?
(If the gap keyframe K is unreleased, token K+0.5 s lacks it at t0-0.5 s and token K+1.0 s lacks it at t0-1.0 s.)"""
import json, sys
sys.path.insert(0, "E:/Projects/TanitAD-artifacts/vagt/forecast")
import extract_nt_prev10 as X
job = json.load(open(X.JOB, encoding="utf-8"))
w05, _, _ = X.plan(job, 500000, ("F:/vagt_run/forecast_frames/navtest_prev",))
m = json.load(open("F:/vagt_run/forecast_frames/navtest_prev10/MANIFEST.json"))
a = {(k[0], k[1], b) for k, v in w05.items() for b in v}
b = {(x["log"], x["cam"], x["frame"]) for x in m["missing"]}
print("missing at t0-0.5:", len(a), "missing at t0-1.0:", len(b), "same images:", len(a & b), "only -0.5:", len(a - b), "only -1.0:", len(b - a))
print("ZZSAME" if a == b else "ZZDIFFERENT")
