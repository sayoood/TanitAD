"""MM 2026-12-18: R10-RL kit fix after gate #1 on d3e50e9a refused G-EVAL.

1. st_gate passes --eval-remap-overrides "$CODE/stack/ops/refcv8nt_eval_remap_thor.json" to `launch_gate.py run`
   (every other NT kit does; without it G-EVAL cannot build the eval model from the Thor file names).
2. A live gate refuses a missing remap file and an --import-evidence dir that holds no G-*.json
   (the gate globs G-*.json directly in the import dir; naming the parent of evidence/ read INCOMPLETE).
3. Tests for both, each with its control.
Writes new/<name>; LF only; refuses if any anchor is not found exactly once.
"""
import sys
from pathlib import Path

D = Path(__file__).resolve().parent


def sub1(text, old, new, what):
    n = text.count(old)
    if n != 1:
        sys.exit(f"anchor {what!r} found {n} times")
    return text.replace(old, new)


sh = (D / "r10rl_prelaunch.sh.orig").read_bytes().decode("utf-8")
assert "\r" not in sh

old_guard = ('  [ "$DRY" = 1 ] || { [ -n "$GATEGO" ] && [ -s "$GATEGO" ] || die "no --gate-go-file: the MINT needs the PI\'s go for the gate (this kit never writes it)"; '
             'need_file "$FINAL" "run fillfinal first"; gpu_take; mkdir -p "$GATE_OUT"; }\n')
new_guard = ('  local EVO="$CODE/stack/ops/refcv8nt_eval_remap_thor.json"    # MM 2026-12-18: G-EVAL builds the eval model under the Thor file names; gate #1 on d3e50e9a FAILED G-EVAL without it (every other NT kit passes it)\n'
             '  [ "$DRY" = 1 ] || { [ -n "$GATEGO" ] && [ -s "$GATEGO" ] || die "no --gate-go-file: the MINT needs the PI\'s go for the gate (this kit never writes it)"; '
             'need_file "$EVO" "the NT eval remap: G-EVAL cannot build the eval model without it"; '
             '[ -z "$IMPEV" ] || compgen -G "$IMPEV/G-*.json" > /dev/null || die "--import-evidence $IMPEV holds no G-*.json: name the evidence/ dir itself (the gate globs G-*.json directly in it; its parent reads INCOMPLETE, MM 2026-12-18)"; '
             'need_file "$FINAL" "run fillfinal first"; gpu_take; mkdir -p "$GATE_OUT"; }\n')
sh = sub1(sh, old_guard, new_guard, "st_gate guard")

old_run = '--out-dir "$GATE_OUT" --eval-kit /home/nvidia ${GX[@]+"${GX[@]}"}\n'
new_run = '--out-dir "$GATE_OUT" --eval-kit /home/nvidia --eval-remap-overrides "$EVO" ${GX[@]+"${GX[@]}"}\n'
sh = sub1(sh, old_run, new_run, "launch_gate run line")

(D / "new").mkdir(exist_ok=True)
(D / "new" / "r10rl_prelaunch.sh").write_bytes(sh.encode("utf-8"))

t = (D / "test_r10rl_thor_kit.py.orig").read_bytes().decode("utf-8")
assert "\r" not in t

old_doc = "* prelaunch : `--dry-run all` prints the steps in order, takes no lock; a live stage refuses without a go file; the gate refuses without its own go file; the .sh is LF;\n"
new_doc = ("* prelaunch : `--dry-run all` prints the steps in order, takes no lock; a live stage refuses without a go file; the gate refuses without its own go file; the .sh is LF;\n"
           "              the gate passes the NT eval remap, and a live gate refuses a missing remap and an --import-evidence dir without G-*.json (MM 2026-12-18);\n")
t = sub1(t, old_doc, new_doc, "docstring prelaunch line")

anchor = "\n\ndef test_a_live_stage_refuses_without_a_go_file_and_the_gate_without_its_own(tmp_path):\n"
new_tests = '''

def test_the_gate_passes_the_nt_eval_remap():
    """MM 2026-12-18: gate #1 on d3e50e9a FAILED G-EVAL because st_gate never passed --eval-remap-overrides (every other NT kit does). The remap is the
    shipped tree's own file, named on the one launch_gate line; a fill or fillfinal command never carries it (control)."""
    r = sh("--dry-run", "gate", "--code", "/c/code", "--commit", COMMIT, "--work", "/tmp/w")
    line = [ln for ln in r.stdout.splitlines() if "launch_gate.py run" in ln]
    assert r.returncode == 0 and len(line) == 1, r.stdout
    assert "--eval-remap-overrides /c/code/stack/ops/refcv8nt_eval_remap_thor.json" in line[0], line[0]
    r = sh("--dry-run", "fillfinal", "--code", "/c/code", "--commit", COMMIT, "--work", "/tmp/w")
    assert r.returncode == 0 and "--eval-remap-overrides" not in r.stdout, r.stdout


def test_the_live_gate_refuses_a_missing_remap_and_an_evidence_parent_dir(tmp_path):
    """MM 2026-12-18: the gate globs G-*.json directly in each --import-evidence dir, so naming the PARENT of evidence/ read INCOMPLETE on d3e50e9a.
    A live gate refuses that dir and a missing remap BEFORE the GPU lock; the evidence/ dir itself passes both checks and the gate then stops at the
    missing final argv (control: the refusal is the check, not the setup)."""
    if _bash() is None:
        pytest.skip("no Git bash on this host")
    p = lambda x: str(x).replace("\\\\", "/")
    code = tmp_path / "code"
    (code / "stack" / "ops").mkdir(parents=True)
    dev = tmp_path / "dev"
    (dev / "evidence").mkdir(parents=True)
    (dev / "evidence" / "G-SUITE-PINNED.json").write_text("{}\\n")
    go = tmp_path / "go.txt"
    go.write_text("go\\n")
    base = ("gate", "--code", p(code), "--commit", COMMIT, "--work", p(tmp_path / "w"), "--go-file", p(go), "--gate-go-file", p(go))
    r = sh(*base, "--import-evidence", p(dev / "evidence"))
    assert r.returncode == 10 and "the NT eval remap" in r.stdout and "waiting for the Thor GPU lock" not in r.stdout, r.stdout      # no remap file in the tree
    (code / "stack" / "ops" / "refcv8nt_eval_remap_thor.json").write_text('{"--join3d": "/x"}\\n')
    r = sh(*base, "--import-evidence", p(dev))
    assert r.returncode == 10 and "holds no G-*.json" in r.stdout and "evidence/ dir itself" in r.stdout, r.stdout                      # the parent dir
    assert "waiting for the Thor GPU lock" not in r.stdout and not (tmp_path / "w" / "gate").exists()
    r = sh(*base, "--import-evidence", p(dev / "evidence"))
    assert r.returncode == 10 and "run fillfinal first" in r.stdout and "holds no G-*.json" not in r.stdout, r.stdout                 # control: the evidence/ dir passes
    r = sh(*base)
    assert r.returncode == 10 and "run fillfinal first" in r.stdout, r.stdout                                                         # control: no import dir, no check
'''
idx = t.find(anchor)
if idx < 0 or t.count(anchor) != 1:
    sys.exit("anchor for the new tests not found exactly once")
t = t[:idx] + new_tests + t[idx:]
(D / "new" / "test_r10rl_thor_kit.py").write_bytes(t.encode("utf-8"))
print("OK", len(sh), len(t))
