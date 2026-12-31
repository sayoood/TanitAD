"""Derive stack/scripts/r10bev_prelaunch.sh from stack/scripts/a1x_prelaunch.sh by NAMED edits; each must hit exactly the stated count.

    python mk_r10bev_prelaunch.py [--src stack/scripts/a1x_prelaunch.sh] [--out stack/scripts/r10bev_prelaunch.sh]

a1x_prelaunch.sh is itself generated from nt_prelaunch.sh @8cc8f869 (E1-E6 of gen/mk_a1x_prelaunch.py); its warm-restart staging (E4: R1 stage A1's ckpt.pt into --out, R2
staged EMA == A1's model_ema.pt) and its A1 ZEROGRAD_ALLOW inheritance (E5) are KEPT unchanged. The edits below are the R10-BEV ones (X1..X9).
"""
import argparse
import hashlib
import sys

ap = argparse.ArgumentParser()
ap.add_argument("--src", default="stack/scripts/a1x_prelaunch.sh")
ap.add_argument("--out", default="stack/scripts/r10bev_prelaunch.sh")
a = ap.parse_args()
s = open(a.src, encoding="utf-8", newline="").read()
src_sha = hashlib.sha256(s.encode("utf-8")).hexdigest()
EDITS = []


def sub(name, old, new, n=1):
    global s
    c = s.count(old)
    assert c == n, f"edit {name}: expected {n} hit(s), found {c}"
    s = s.replace(old, new)
    EDITS.append(name)


# X0: HERE as a NATIVE path when the shell offers one (Git-bash `pwd -W`: a Windows python cannot open an MSYS /c/... path -- the dev-box dry-run failure a1x's RUNBOOK
# finding 5 recorded); on Linux / Thor `pwd -W` fails and the plain `pwd` is used, so Thor behaviour is unchanged.
sub("X0-here-native", 'HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"', 'HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && { pwd -W 2>/dev/null || pwd; })"')
sub("X1-arm-default","ARM=nt-a1x-cont-s0; OUTROOT=", "ARM=nt-r10bev-s0; OUTROOT=")
sub("X2-arm-case", 'case "$ARM" in nt-a1x-cont-s0) ;; *) echo "REFUSED: --arm must be nt-a1x-cont-s0 (A1X-C; A1 itself is launched by nt_prelaunch.sh)"; exit 2;; esac',
    'case "$ARM" in nt-r10bev-s0) ;; *) echo "REFUSED: --arm must be nt-r10bev-s0 (R10-BEV; A1X-C is launched by a1x_prelaunch.sh, A1 by nt_prelaunch.sh)"; exit 2;; esac')
sub("X3-profile-NOI", 'L.PROFILES["refcv8-nt-x4c"]["open_items"]', 'L.PROFILES["r10bev"]["open_items"]')
sub("X3-profile-NPI", 'p = L.PROFILES["refcv8-nt-x4c"]; print(', 'p = L.PROFILES["r10bev"]; print(')
sub("X3-profile-run", "A=(run --profile refcv8-nt-x4c --stage thor", "A=(run --profile r10bev --stage thor")
# X4: the argv that is bound / gated / minted / fired is the FILLED COPY (per commit, outside the tree, never the git file)
sub("X4-argv-paths", 'C12="${COMMIT:0:12}"; ARGV="$CODE/stack/ops/runs.d/$ARM.argv.json"; BD=',
    'C12="${COMMIT:0:12}"; ARGV_GIT="$CODE/stack/ops/runs.d/$ARM.argv.json"; ARGV="$OUTROOT/r10bev_filled/$C12/$ARM.argv.json"; BD=')
sub("X4-fill-step", '[ -f "$ARGV" ] || die "no committed argv at $ARGV"\n',
    '''[ -f "$ARGV_GIT" ] || die "no committed argv at $ARGV_GIT"
# R10-BEV (X4): fill a COPY of the committed argv (the two `@@FILL:` label markers from $R10BEV_LABELS / $R10BEV_LABELS_MD5) and REFUSE a PENDING-CALIBRATION placeholder,
# in every mode (the binding records, the token and the supervisor all bind THIS copy's sha256). The git file is never written. r10bev_fill_argv.py reuses
# r10bev_provider's own fill helpers; its verdict is read from its ARTIFACT (the marker line), never from $?.
mkdir -p "$WORK" "$(dirname "$ARGV")" 2>/dev/null
"$PY" "$HERE/r10bev_fill_argv.py" --git-argv "$ARGV_GIT" --out "$ARGV" > "$WORK/fill_argv.txt" 2>&1 9>&- 200>&-
[ "$(grep -c '^ZZR10BEVFILL-OKZZ' "$WORK/fill_argv.txt")" = 1 ] || die "the R10-BEV argv fill refused: $(tr -d '\\r' < "$WORK/fill_argv.txt" | grep -v '^$' | head -4 | tr '\\n' ' ')"
say "filled argv: $(tr -d '\\r' < "$WORK/fill_argv.txt" | grep -E '^FILL-OK (filled|git_argv_file)' | tr '\\n' ' ')"
[ -f "$ARGV" ] || die "no filled argv at $ARGV"
''')
# X5: the stage record is this arm's own (A1X-C's a1x_stage_record.json is left alone)
sub("X5-stage-record", 'RECORD="$OUTROOT/a1x_stage_record.json"', 'RECORD="$OUTROOT/r10bev_stage_record.json"')
sub("X5-stage-record-read", '"$OUTROOT/a1x_stage_record.json")" = R1_PASS', '"$OUTROOT/r10bev_stage_record.json")" = R1_PASS')
# X6: Thor-only gate preflights: the label store the argv names exists and hashes to the argv's md5; A1's ckpt (the warm-restart source) is there
sub("X6-gate-preflights", '''    [ -s "$NT/DONE_A1.json" ] && pf PF-OK e1-done || pf PF-FAIL e1-done
''', '''    [ -s "$NT/DONE_A1.json" ] && pf PF-OK e1-done || pf PF-FAIL e1-done
    M="$(md5sum "$(argv_get --r10-bev-labels)" 2>/dev/null | cut -c1-32)"; [ "${#M}" = 32 ] && [ "$M" = "$(argv_get --r10-bev-labels-md5)" ] && pf PF-OK md5--r10-bev-labels || pf PF-FAIL "md5--r10-bev-labels:${M:-missing}"
    [ -s "${A1_DIR:-/home/nvidia/r8ns/nt/runs/nt-a1-s0}/ckpt.pt" ] && [ -s "${A1_DIR:-/home/nvidia/r8ns/nt/runs/nt-a1-s0}/model_ema.pt" ] && pf PF-OK a1-warm-restart-source || pf PF-FAIL a1-warm-restart-source
''')
sub("X6-gate-dry-note", "DRY: skipping Thor-only preflights (ACK, theta_DEC, v9 md5s, held-out sha,", "DRY: skipping Thor-only preflights (ACK, theta_DEC, v9 md5s, r10-bev label md5, A1 ckpt, held-out sha,")
sub("X7-bind-dry-line", 'say "DRY: lock+empty-GPU; map', 'say "DRY: (filled argv $ARGV) lock+empty-GPU; map')
sub("X8-usage-1", 'usage: nt_prelaunch.sh [--dry-run] bind|gate|fire --code DIR --commit SHA40 [--arm A]"; exit 2; }', 'usage: r10bev_prelaunch.sh [--dry-run] bind|gate|fire --code DIR --commit SHA40 [--arm nt-r10bev-s0]  (env R10BEV_LABELS, R10BEV_LABELS_MD5)"; exit 2; }')
sub("X8-usage-2", '*) echo "usage: nt_prelaunch.sh [--dry-run] bind|gate|fire --code DIR --commit SHA40 [--arm A]"; exit 2;;', '*) echo "usage: r10bev_prelaunch.sh [--dry-run] bind|gate|fire --code DIR --commit SHA40 [--arm nt-r10bev-s0]"; exit 2;;')
sub("X8-say-tag", 'say() { echo "[nt-prelaunch:$MODE:$ARM] $*"; }', 'say() { echo "[r10bev-prelaunch:$MODE:$ARM] $*"; }')
# header: replace the a1x header's two lines
head_old = s.split("\n", 3)
assert head_old[0] == "#!/usr/bin/env bash" and head_old[1].startswith("# GENERATED by gen/mk_a1x_prelaunch.py") and head_old[2].startswith("# A1X-C (PREREG_NT_DECIDE_AMENDMENT2)")
hdr = ("#!/usr/bin/env bash\n# GENERATED by gen/mk_r10bev_prelaunch.py from stack/scripts/a1x_prelaunch.sh (sha256 " + src_sha[:16] + ") -- edits: " + ", ".join(EDITS) + ".\n"
       "# R10-BEV (PREREG_R10BEV) pre-launch kit: profile r10bev, arm nt-r10bev-s0, a WARM RESTART from A1's step-12,478 ckpt.pt staged into --out (R1/R2, kept from a1x_prelaunch.sh).\n"
       "# Modes: bind | gate | fire (+ --dry-run). Needs env R10BEV_LABELS + R10BEV_LABELS_MD5 (the argv's two @@FILL markers) in EVERY mode; refuses PENDING-CALIBRATION in every mode.\n"
       "# Everything below this line is a1x_prelaunch.sh's header, kept for the record (it describes A1X-C; read the lines above for what is different).\n")
s = s.replace("\n".join(head_old[:3]) + "\n", hdr + "# " + head_old[2][2:] + "\n", 1)
open(a.out, "w", encoding="utf-8", newline="").write(s)
print("edits:", EDITS)
print("src sha256", src_sha, "-> out sha256", hashlib.sha256(s.encode("utf-8")).hexdigest())
