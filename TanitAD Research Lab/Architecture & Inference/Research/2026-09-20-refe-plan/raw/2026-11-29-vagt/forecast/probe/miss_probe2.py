"""Second probe for the 6 tokens with no t0-0.5 s frame: (a) do the prev zips of the same log/cam hold OTHER frames (path layout OK)?
(b) what does the OpenScene scene pickle hold before t0 (timestamp gap)?  (c) does ttc_dump_hist.py check the predecessor's dt?"""
import json, os, pickle, zipfile
OUT = "F:/vagt_run/forecast_frames/navtest_prev"
PK = "F:/Archive/devbox-C/navsim/data/openscene/navsim_logs/test"
T = [("2021.06.03.12.02.06_veh-35_00233_00609", "10290037"), ("2021.06.03.12.02.06_veh-35_00233_00609", "210a1c9c"),
     ("2021.06.03.17.06.58_veh-35_02943_03220", "da01de71"), ("2021.06.28.15.02.02_veh-38_02398_02848", "0536ffc8"),
     ("2021.06.28.15.02.02_veh-38_02398_02848", "ea789512"), ("2021.06.28.16.29.11_veh-38_03263_03766", "e7d6dc36")]
for log in sorted(set(t[0] for t in T)):
    n = {ch: len(zipfile.ZipFile(f"{OUT}/{log}_{ch}.zip").namelist()) if os.path.exists(f"{OUT}/{log}_{ch}.zip") else 0
         for ch in ("CAM_F0", "CAM_L0", "CAM_R0", "CAM_B0")}
    print("prev zip frames", log, n)
    fr = pickle.load(open(f"{PK}/{log}.pkl", "rb"))
    ts = [f["timestamp"] for f in fr]
    tok = [f["token"] for f in fr]
    for lg, tk in T:
        if lg != log:
            continue
        i = [k for k, t in enumerate(tok) if t.startswith(tk)]
        if not i:
            print("  token", tk, "NOT in pickle")
            continue
        i = i[0]
        d = [(ts[j] - ts[i]) / 1e3 for j in range(max(0, i - 3), i + 1)]
        print(f"  token {tk} frame {i}/{len(fr)}: dt to frames i-3..i (ms) {[round(x) for x in d]}")
    gaps = [(ts[k] - ts[k - 1]) / 1e3 for k in range(1, len(ts))]
    print(f"  pickle frames {len(fr)}; dt median {sorted(gaps)[len(gaps)//2]:.0f} ms; dt > 700 ms at {sum(g > 700 for g in gaps)} places")
