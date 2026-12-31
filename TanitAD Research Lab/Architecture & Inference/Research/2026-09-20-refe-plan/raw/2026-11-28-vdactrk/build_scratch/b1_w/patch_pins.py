import re, sys
TIP = "E:/Projects/TanitAD-artifacts/vdactrk/tmp/b1/tip/TanitAD Research Lab/Architecture & Inference/Research/2026-09-20-refe-plan/refe/"
OUT = "E:/Projects/TanitAD-artifacts/vdactrk/build/b1/refe/"
NEW = '"refe_vdt_s0", "refe_vdt_s1", "refe_vdt_shuf"'
NOTE = "  # + the 3 VDT profiles (PREREG_VDAC_TRK B1, 2026-11-28)"
files = ["test_vdac_gate.py", "test_scorer1p6_gate.py", "test_safehead_ds.py", "test_div_gate.py", "test_dose_gate.py",
         "test_field_p7_profile.py", "test_rep_gate.py", "test_scorerft_profile.py"]
for f in files:
    s = open(TIP + f, encoding="utf-8", newline="").read()
    n0 = s
    lines = s.split("\n")
    for i, ln in enumerate(lines):
        if "L.PROFILES" not in ln:
            continue
        o = ln
        if f == "test_scorerft_profile.py":
            if "SH_NAMES = {" in ln:
                ln = ln.replace('"refe_safehead_s1"}', '"refe_safehead_s1", ' + NEW + "}", 1)
        if "== 55" in ln:
            ln = ln.replace("== 55", "== 58", 1)
        if '"refe_ds_ep_red"}' in ln:
            ln = ln.replace('"refe_ds_ep_red"}', '"refe_ds_ep_red", ' + NEW + "}", 1)
        if ln != o and "# + the 3 VDT" not in ln and f != "test_safehead_ds.py":
            ln = ln.rstrip("\r") + NOTE
        lines[i] = ln
    s = "\n".join(lines)
    if f == "test_scorerft_profile.py":
        s = s.replace('"refe_safehead_s0", "refe_safehead_s1"}', '"refe_safehead_s0", "refe_safehead_s1", ' + NEW + "}", 1) if NEW not in s else s
    print(f, "changed" if s != n0 else "UNCHANGED")
    if s != n0:
        open(OUT + f, "w", encoding="utf-8", newline="").write(s)
