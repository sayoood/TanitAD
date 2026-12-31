"""B-F3: writes gate_stage/test_profile_pins.patch (precedent: SAFE-HEAD's test_profile_pins.patch).  Nine REFe tests pin the profile SET / COUNT at the remote tip (62 profiles, 4 of them VAGT-TRK);
the three forecast profiles make it 65.  Reads each test file READ-ONLY from the mirror's remote-tip ref with `git show` (nothing in the mirror is touched), edits a copy in memory, and diffs.
Apply inside the landed refe dir:   patch -p1 < test_profile_pins.patch          Base ref: origin/agent/arch-inf-20260803 (5455de1d at the time of writing).
    python make_pin_patch.py"""
import difflib
import subprocess
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
MIRROR = "C:/Users/Admin/tanitad-push"
REF = "refs/remotes/origin/agent/arch-inf-20260803"
R = "TanitAD Research Lab/Architecture & Inference/Research/2026-09-20-refe-plan/refe"
FILES = ["test_div_gate", "test_dose_gate", "test_field_p7_profile", "test_rep_gate", "test_s1zsm_gate", "test_safehead_ds", "test_scorer1p6_gate", "test_scorerft_profile", "test_vdac_gate"]
OLDSET = '"refe_vagt_f8_shuf"}'
NEWSET = '"refe_vagt_f8_shuf", "refe_vagt_hf8", "refe_vagt_hf8_s1", "refe_vagt_hf8_rep"}'
NOTE = "  # + the 3 VAGT-FORECAST profiles (PREREG_VAGT_FORECAST, 2026-12-01)"


def show(name):
    r = subprocess.run(["git", "-C", MIRROR, "show", f"{REF}:{R}/{name}.py"], capture_output=True)
    assert r.returncode == 0, r.stderr.decode()[:200]
    return r.stdout.decode("utf-8")


def edit(text):
    out, changed = [], 0
    for ln in text.split("\n"):
        eol = "\r" if ln.endswith("\r") else ""
        body = ln[:-1] if eol else ln
        if "PROFILES" in body and (OLDSET in body or "len(L.PROFILES) == 62" in body):
            new = body.replace(OLDSET, NEWSET).replace("len(L.PROFILES) == 62", "len(L.PROFILES) == 65")
            if new != body:
                # keep the trailing comment chain: append our note at its end
                new = new + NOTE
                body, changed = new, changed + 1
        out.append(body + eol)
    return "\n".join(out), changed


patch = ["# 9 REFe tests pin the post-tip profile SET / COUNT; add the 3 VAGT-FORECAST profiles (62 -> 65; test_rep_gate's subtracted set gains the 3 names, so its 19 stays).",
         f"# Base: {REF} (5455de1d).  Apply inside PK/refe: patch -p1 < test_profile_pins.patch\n"]
report = []
for f in FILES:
    a = show(f)
    b, n = edit(a)
    if f == "test_scorerft_profile":              # SH_NAMES is a bare set literal on its own line (no PROFILES token): add the names there
        assert n == 0
        lines = b.split("\n")
        hit = [i for i, ln in enumerate(lines) if "SH_NAMES = {" in ln and OLDSET in ln]
        assert len(hit) == 1, hit
        lines[hit[0]] = lines[hit[0]].replace(OLDSET, NEWSET) + NOTE
        b, n = "\n".join(lines), 1
    assert n >= 1, f"{f}: no pinned line found"
    report.append((f, n))
    patch.append("diff --git a/%s.py b/%s.py\n" % (f, f) + "".join(difflib.unified_diff(a.splitlines(keepends=True), b.splitlines(keepends=True), f"a/{f}.py", f"b/{f}.py", n=3)))
(HERE / "test_profile_pins.patch").write_text("\n".join(patch), encoding="utf-8", newline="\n")
print("edited lines per file:", report)
