"""MM 2026-11-29: stage the VAGT-TRK launch_gate registration for land.py (card section 13; land ONLY after VDAC-TRK train_s0 has started).
usage: python prep.py <tip-sha>      (cwd anywhere; writes mm/land/vagtlg/stage/{files/,items.json,PATCHED_LG.sha256})
- refe/launch_gate.py = the TIP's bytes with vagt/build/patches/launch_gate_vagt.diff applied (patch -p1, must apply cleanly; re-done on every tip)
- the VAGT build files + 4 tests -> refe/ and refe/tests/ (new files: base=<absent> asserted)
- the pre-land evidence (frz_test.sh, STATE.txt, sweep copy) -> raw/2026-11-29-vagt/freeze/"""
import hashlib, json, os, shutil, subprocess, sys

tip = sys.argv[1]
M = "C:/Users/Admin/tanitad-push"
G = ["git", "-C", M]
W = "E:/Projects/TanitAD-artifacts/mm/land/vagtlg/"
ST = W + "stage/"
V = "E:/Projects/TanitAD-artifacts/vagt/"
PKR = "TanitAD Research Lab/Architecture & Inference/Research/2026-09-20-refe-plan/"


def blob(rp):
    r = subprocess.run(G + ["rev-parse", f"{tip}:{rp}"], capture_output=True, encoding="utf-8")
    return r.stdout.strip() if r.returncode == 0 else "<absent>"


items = []
# 1. launch_gate.py patched on the tip's bytes
lg = PKR + "refe/launch_gate.py"
work = ST + "patchwork/refe/"
os.makedirs(work, exist_ok=True)
raw = subprocess.run(G + ["-c", "core.autocrlf=false", "show", f"{tip}:{lg}"], capture_output=True).stdout
assert len(raw) > 100000, len(raw)
open(work + "launch_gate.py", "wb").write(raw)
r = subprocess.run(["patch", "-p1", "--no-backup-if-mismatch", "-d", ST + "patchwork", "-i", V + "build/patches/launch_gate_vagt.diff"], capture_output=True, encoding="utf-8")
print(r.stdout.strip(), r.stderr.strip())
assert r.returncode == 0 and "FAILED" not in r.stdout and "fuzz" not in r.stdout.lower(), "patch failed or applied with fuzz"
pat = open(work + "launch_gate.py", "rb").read()
assert pat.count(b"import vagt_gate as VAG") == 1 and pat.count(b'prof.get("runner") == "vagt"') == 1 and pat.count(b"VAG.refusals(prof, argv)") == 1
dst = ST + "files/refe/launch_gate.py"
os.makedirs(os.path.dirname(dst), exist_ok=True)
shutil.copyfile(work + "launch_gate.py", dst)
b = blob(lg)
assert b != "<absent>"
items.append([lg, dst, "raw", "base=" + b])
open(ST + "PATCHED_LG.sha256", "w").write(hashlib.sha256(pat).hexdigest() + "  launch_gate.py (tip %s, base blob %s)\n" % (tip, b))
# 1b. the 9 closure tests that enumerate PROFILES, edited on the TIP's bytes (vagt_test_edits.py refuses unless every pattern matches exactly once)
TESTS = ("test_div_gate.py", "test_dose_gate.py", "test_vdac_gate.py", "test_rep_gate.py", "test_s1zsm_gate.py", "test_scorer1p6_gate.py",
         "test_scorerft_profile.py", "test_safehead_ds.py", "test_field_p7_profile.py")
for f in TESTS:
    open(work + f, "wb").write(subprocess.run(G + ["-c", "core.autocrlf=false", "show", f"{tip}:{PKR}refe/{f}"], capture_output=True, check=True).stdout)
r = subprocess.run([sys.executable, W + "vagt_test_edits.py", work], capture_output=True, encoding="utf-8")
print(r.stdout.strip(), r.stderr.strip()[-400:])
assert r.returncode == 0 and "EDITED 9 files" in r.stdout
for f in TESTS:
    dst = ST + "files/refe/" + f
    shutil.copyfile(work + f, dst)
    b = blob(PKR + "refe/" + f)
    assert b != "<absent>"
    items.append([PKR + "refe/" + f, dst, "raw", "base=" + b])
# 2. VAGT build files into refe/ (new)
NEW = [(f, "refe/" + f) for f in ("agent_head.py", "vagt_gate.py", "vagt_train.py", "vagt_labels.py", "vagt_paths.py", "vagt_checker.py", "vagt_checker_control.py", "make_smoke_fixture.py")]
NEW += [("tests/" + f, "refe/tests/" + f) for f in ("test_agent_head.py", "test_vagt_gate.py", "test_vagt_checker_geo.py", "test_vagt_checker_mft.py")]
for src, rel in NEW:
    dst = ST + "files/" + rel
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copyfile(V + "build/" + src, dst)
    rp = PKR + rel
    assert len(rp) <= 200, rp
    b = blob(rp)
    assert b == "<absent>", ("expected a new file", rp, b)
    items.append([rp, dst, "raw", "base=<absent>"])
# 3. pre-land evidence
for src, rel in (("mm/land/vagtlg/frz_test.sh", "freeze/frz_test.sh"), ("mm/land/vagtlg/STATE.txt", "freeze/FRZ_TEST_STATE.txt"),
                 ("mm/land/vagtlg/run_gate_sweep_frz.cmd", "freeze/run_gate_sweep_frz.cmd"), ("vagt/logs/FRZ_SWEEP_STATE.txt", "freeze/FRZ_SWEEP_STATE.txt"),
                 ("mm/land/vagtlg/prep.py", "freeze/prep.py"), ("mm/land/vagtlg/vagt_test_edits.py", "freeze/vagt_test_edits.py"),
                 ("mm/land/vagtlg/frz_rerun.sh", "freeze/frz_rerun.sh"), ("mm/land/vagtlg/RERUN_STATE.txt", "freeze/FRZ_RERUN_STATE.txt")):
    s = "E:/Projects/TanitAD-artifacts/" + src
    assert os.path.isfile(s), s
    dst = ST + "files/raw/" + rel
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copyfile(s, dst)
    rp = PKR + "raw/2026-11-29-vagt/" + rel
    assert len(rp) <= 200, rp
    items.append([rp, dst, "raw", "base=" + blob(rp)])
json.dump(items, open(ST + "items.json", "w", encoding="utf-8"), indent=1)
print(len(items), "items; patched launch_gate sha256", hashlib.sha256(pat).hexdigest()[:16])
