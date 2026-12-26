"""Level 2 + VAGT-FORECAST ONE-closure gate change: writes launch_gate_l2.diff and test_profile_pins_f_l2.patch next to this file.
Reads files READ-ONLY from the mirror with `git show <base>:<path>` (no ref, index or worktree is touched).
Apply, inside PK/refe, in this order:  patch -p1 < vagt_gate_forecast.patch ; patch -p1 < launch_gate_l2.diff ; patch -p1 < test_profile_pins_f_l2.patch
    python make_combined.py --base d5b35dde72729648287f33ba07049ec866c8b30d
"""
import argparse
import difflib
import subprocess
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
MIRROR = "C:/Users/Admin/tanitad-push"
R = "TanitAD Research Lab/Architecture & Inference/Research/2026-09-20-refe-plan/refe"
FILES = ["test_div_gate", "test_dose_gate", "test_field_p7_profile", "test_rep_gate", "test_s1zsm_gate", "test_safehead_ds", "test_scorer1p6_gate", "test_scorerft_profile", "test_vdac_gate"]
FC = ["refe_vagt_hf8", "refe_vagt_hf8_s1", "refe_vagt_hf8_rep"]
L2 = ["refe_l2_s0", "refe_l2_s1", "refe_l2_red", "refe_l2_s0red"]   # == sorted(l2_gate.profiles()) (asserted in the verification run)
OLDSET = '"refe_vagt_f8_shuf"}'
NEWSET = '"refe_vagt_f8_shuf", ' + ", ".join(f'"{n}"' for n in FC + L2) + "}"
OLDN, NEWN = 62, 62 + len(FC) + len(L2)
NOTE = "  # + the 3 VAGT-FORECAST profiles (PREREG_VAGT_FORECAST, 2026-12-01)  # + the 4 LEVEL 2 profiles (PREREG_LEVEL2, 2026-12-02)"


def show(base, path):
    r = subprocess.run(["git", "-C", MIRROR, "show", f"{base}:{R}/{path}"], capture_output=True)
    assert r.returncode == 0, r.stderr.decode()[:200]
    return r.stdout.decode("utf-8")


def udiff(name, a, b):
    return f"diff --git a/{name} b/{name}\n" + "".join(difflib.unified_diff(a.splitlines(keepends=True), b.splitlines(keepends=True), f"a/{name}", f"b/{name}", n=3))


def insert_after(lines, anchor_pred, new, what):
    hit = [i for i, ln in enumerate(lines) if anchor_pred(ln)]
    assert len(hit) == 1, (what, hit)
    return lines[:hit[0] + 1] + new + lines[hit[0] + 1:]


def l2_launch_gate(base):
    a = show(base, "launch_gate.py")
    assert "\r" not in a, "CRLF source: this generator assumes LF"
    ln = a.split("\n")
    ln = insert_after(ln, lambda s: s == "PROFILES.update(VAG.profiles())", [
        "",
        "# LEVEL 2 (PREREG_LEVEL2.md, FROZEN sha256 fb33a40a): the scorer-stack trainer refe/l2_train.py on C1's frozen visual_ctx.  Profiles refe_l2_s0 / _s1 / _red (+ _s0red: s0 and red in one trunk pass),",
        "# rules and checks live in refe/l2_gate.py (runner \"l2\").  NEW dicts: no existing profile's fingerprint moves.",
        "import l2_gate as L2G  # noqa: E402",
        "PROFILES.update(L2G.profiles())"], "hunk1")
    ln = insert_after(ln, lambda s: s == "        out += VAG.refusals(prof, argv)", [
        "    if prof.get(\"l2_rules\"):                             # Level 2 scorer trainer: the exact flag set, G-DVB coverage of every parser dest, a fresh --out",
        "        out += L2G.refusals(prof, argv)"], "hunk2")
    # hunk 3: after the vagt runner branch's `return status` (the 3rd line after the branch head)
    i = [k for k, s in enumerate(ln) if s.startswith('    if prof.get("runner") == "vagt":')]
    assert len(i) == 1 and ln[i[0] + 3] == "        return status", i
    ln[i[0] + 4:i[0] + 4] = [
        "    if prof.get(\"runner\") == \"l2\":                       # refe/l2_train.py (Level 2 scorer stack): its own BUILD / SMOKE runs and checks, refe/l2_gate.py",
        "        L2G.run_checks(prof, argv, pkg, out_dir, want=want, emit=emit, arm=arm, rehearsal=rehearsal, data=data,",
        "                       suite=lambda: suite_check(prof, pkg, evidence=suite_evidence, key=key, commit=commit, arm=arm, rehearsal=rehearsal))",
        "        return status"]
    return a, "\n".join(ln)


def edit_pins(text):
    out, changed = [], 0
    for ln in text.split("\n"):
        eol = "\r" if ln.endswith("\r") else ""
        body = ln[:-1] if eol else ln
        if "PROFILES" in body and (OLDSET in body or f"len(L.PROFILES) == {OLDN}" in body):
            new = body.replace(OLDSET, NEWSET).replace(f"len(L.PROFILES) == {OLDN}", f"len(L.PROFILES) == {NEWN}")
            if new != body:
                body, changed = new + NOTE, changed + 1
        out.append(body + eol)
    return "\n".join(out), changed


SUITE_TOKENS = {"test_l2_train": "ZZL2TRAIN_PASS", "test_l2_data": "ZZL2DATA_PASS", "test_l2_gate": "ZZL2GATE_PASS"}   # l2_gate.SUITE (gate_stage/l2_gate.py:59-60)
MAIN_LINES = ["",
              "",
              "if __name__ == \"__main__\":      # G-SUITE runs this file AS A SCRIPT (`python {n}.py --fast`, l2_gate.SUITE) and needs rc 0 + the token on stdout",
              "    _rc = pytest.main([\"-q\", \"-p\", \"no:cacheprovider\", __file__])",
              "    if _rc == 0:",
              "        print(\"{tok}\")",
              "    sys.exit(int(_rc))"]


def suite_mains(build_tests):
    """Per-file EOL preserving (the build tests are CRLF / mixed): raw bytes in, raw lines out."""
    out = []
    for n, tok in SUITE_TOKENS.items():
        a = (Path(build_tests) / f"{n}.py").read_bytes().decode("utf-8")
        assert "__main__" not in a and "ZZL2" not in a and "import pytest" in a and "import sys" in a, n
        eol = "\r\n" if a.rstrip("\n").endswith("\r") else "\n"
        base = a if a.endswith("\n") else a + eol
        b = base + "".join(ln.format(n=n, tok=tok) + eol for ln in MAIN_LINES)
        al, bl = a.split("\n"), base.split("\n")
        al = [x + "\n" for x in al[:-1]] + ([al[-1]] if al[-1] else [])
        bl = [x + "\n" for x in b.split("\n")[:-1]]
        out.append(f"diff --git a/{n}.py b/{n}.py\n" + "".join(difflib.unified_diff(al, bl, f"a/{n}.py", f"b/{n}.py", n=3)))
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--l2-tests", default="E:/Projects/TanitAD-artifacts/level2/build/tests", help="the Level 2 build's tests/ (diffed against; the patch applies to the COPIES landed in refe/)")
    ns = ap.parse_args()
    base = ns.base
    (HERE / "l2_suite_mains.patch").write_bytes(suite_mains(ns.l2_tests).encode("utf-8"))
    a, b = l2_launch_gate(base)
    d = udiff("launch_gate.py", a, b)
    assert d.count("\n@@ ") == 3 and d.count("\n+") - d.count("\n+++") == 11, "expected exactly 3 hunks / 11 added lines"
    (HERE / "launch_gate_l2.diff").write_text(d, encoding="utf-8", newline="\n")
    patch = [f"# 9 REFe tests pin the profile SET / COUNT; add the 3 VAGT-FORECAST + 4 LEVEL 2 profiles ({OLDN} -> {NEWN}; test_rep_gate's subtracted set gains the 7 names, so its 19 stays).  REPLACES vagt/forecast/build/gate_stage/test_profile_pins.patch.",
             f"# Base: {base}.  Apply inside PK/refe: patch -p1 < test_profile_pins_f_l2.patch\n"]
    rep = []
    for f in FILES:
        x = show(base, f + ".py")
        y, n = edit_pins(x)
        if f == "test_scorerft_profile":          # SH_NAMES is a bare set literal on its own line
            assert n == 0
            lines = y.split("\n")
            hit = [i for i, ln in enumerate(lines) if "SH_NAMES = {" in ln and OLDSET in ln]
            assert len(hit) == 1, hit
            lines[hit[0]] = lines[hit[0]].replace(OLDSET, NEWSET) + NOTE
            y, n = "\n".join(lines), 1
        assert n >= 1, f"{f}: no pinned line found"
        rep.append((f, n))
        patch.append(udiff(f + ".py", x, y))
    (HERE / "test_profile_pins_f_l2.patch").write_text("\n".join(patch), encoding="utf-8", newline="\n")
    print("launch_gate_l2.diff written; pins edited lines per file:", rep)


main()
