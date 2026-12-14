"""Derive stack/scripts/r10s3_prelaunch.sh from stack/scripts/r10wps_prelaunch.sh by NAMED, COUNTED edits (each must hit exactly the stated count).

    python mk_r10s3_prelaunch.py --src r10wps_prelaunch.sh --out r10s3_prelaunch.sh [--check]

--check regenerates in memory and compares byte-for-byte with --out (silent + exit 0 on a match, exit 1 otherwise). `REMOVE=<edit name>` in the environment skips that one edit
(the RED arm of tests/test_r10s3_prelaunch.py: a generator that lost an edit must fail --check).
"""
import argparse
import hashlib
import os
import sys

ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--check", action="store_true")
a = ap.parse_args()
s = open(a.src, encoding="utf-8", newline="").read()
sha = hashlib.sha256(s.encode("utf-8")).hexdigest()
EDITS = []
SKIP = os.environ.get("REMOVE", "")


def sub(name, old, new, n=1):
    global s
    if name == SKIP:
        return
    c = s.count(old)
    assert c == n, f"edit {name}: expected {n} hit(s), found {c}"
    s = s.replace(old, new)
    EDITS.append(name)


def sub_block(name, start, end, new):
    """Replace s[start .. end+len(end)) -- both markers must occur exactly once."""
    global s
    if name == SKIP:
        return
    assert s.count(start) == 1 and s.count(end) == 1, f"edit {name}: marker counts {s.count(start)}/{s.count(end)}"
    i0 = s.index(start)
    i1 = s.index(end) + len(end)
    assert i0 < i1
    s = s[:i0] + new + s[i1:]
    EDITS.append(name)


# S0: header (the WPS header's lines 2-7 are replaced; line 1 is the shebang)
lines = s.split("\n")
assert lines[0].startswith("#!/usr/bin/env bash") and lines[1].startswith("# DERIVED from stack/scripts/r10bev_prelaunch.sh") and lines[6].startswith("# Everything below this line is r10bev_prelaunch.sh's header")
if "S0-header" != SKIP:
    new_head = (f"# DERIVED from stack/scripts/r10wps_prelaunch.sh (sha256 {sha[:16]}) by FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-12-11-r10s3-launch-kit/gen/mk_r10s3_prelaunch.py -- edits: S0-header, S1-arm-default,\n"
                "#   S2-arm-case (arm -> profile + feed), S3a-e-profile, S4-filled-dir, S5-stage-record, S6-say-tag/manifest, S7-usage, S8-code-not-another-arms-tree, S9-open-values-and-fill (replaces the WPS dose step),\n"
                "#   S11-store-md5-lines, S12-helper-functions, S13-S14-dry-notes, S15-H-before-F (+ store md5 recheck at fire), S16a-c-zerograd-allow (derived per arm, never A1's). Re-run with --check: the committed file is the generator's output byte for byte.\n"
                "# refcv10 S3 pre-launch kit: arms nt-r10s3h-s<N> (profile r10s3-h, --r10-hier-feed live) and nt-r10s3f-s<N> (profile r10s3-f, const), N any non-negative integer, each a WARM RESTART from A1's step-12,478 ckpt.pt staged into --out (R1/R2, kept).\n"
                "# Modes: bind | gate | fire (+ --dry-run). Env for the argv's @@FILL markers: R10S3_STR_LABELS, R10S3_STR_LABELS_MD5 (both arms), R10S3_HIER_CONST, R10S3_HIER_CONST_MD5 (R10-F), R10S3_FILL_<NAME> for any other marker.\n"
                "#   REFUSES (gate and fire; bind may run): any of the open launch_gate values (R10S3_ADMITTED_S2, _R10S3_PREREG_BLOB, _R10S3_COST_CAP, _R10S3_STR_LABELS_MD5, and for R10-F only _R10S3_HIER_CONST_MD5) still None in --code; a filled argv that\n"
                "#   still carries @@FILL / PENDING; a store whose md5 differs from the pinned one; a --code that is another arm's tree; and (fire) R10-F before R10-H's PASS token exists for the same commit (SPEC order: H first).\n"
                "# Everything below this line is r10wps_prelaunch.sh's header (itself r10bev's), kept for the record: it describes the earlier kits; read the lines above for what is different.")
    lines[1:7] = new_head.split("\n")
    s = "\n".join(lines)
    EDITS.append("S0-header")

sub("S1-arm-default", "ARM=nt-r10wps-s0; OUTROOT=", "ARM=nt-r10s3h-s0; OUTROOT=")
sub("S2-arm-case", 'case "$ARM" in nt-r10wps-s0) ;; *) echo "REFUSED: --arm must be nt-r10wps-s0 (R10-WPS; R10-BEV is launched by r10bev_prelaunch.sh, A1X-C by a1x_prelaunch.sh, A1 by nt_prelaunch.sh)"; exit 2;; esac',
    'REFUSE_ARM() { echo "REFUSED: --arm must be nt-r10s3h-s<N> (R10-H) or nt-r10s3f-s<N> (R10-F), N a non-negative integer (R10-WPS is launched by r10wps_prelaunch.sh, R10-SCR by r10scr_prelaunch.sh, R10-BEV by r10bev_prelaunch.sh, A1X-C by a1x_prelaunch.sh, A1 by nt_prelaunch.sh)"; exit 2; }\n'
    'case "$ARM" in nt-r10s3h-s*|nt-r10s3f-s*) case "${ARM##*-s}" in ""|*[!0-9]*) REFUSE_ARM;; esac;; *) REFUSE_ARM;; esac\n'
    'case "$ARM" in nt-r10s3h-s*) PROF=r10s3-h; FEED=live;; *) PROF=r10s3-f; FEED=const;; esac')
sub("S3a-profile", '--profile r10wps --out $BD/capture_dvb.json"', '--profile $PROF --out $BD/capture_dvb.json"')
sub("S3b-profile", '--profile r10wps --out "$BD/capture_dvb.json" >', '--profile "$PROF" --out "$BD/capture_dvb.json" >')
sub("S3c-profile-noi", 'print(len(L.PROFILES["r10wps"]["open_items"]))\' "$CODE")', 'print(len(L.PROFILES[sys.argv[2]]["open_items"]))\' "$CODE" "$PROF")')
sub("S3d-profile-inputs", 'p = L.PROFILES["r10wps"]; print(', 'p = L.PROFILES[sys.argv[2]]; print(')
sub("S3d-profile-inputs-args", 'p["nav_tau_record_default"]]))\' "$CODE")"', 'p["nav_tau_record_default"]]))\' "$CODE" "$PROF")"')
sub("S3e-profile-gate", 'A=(run --profile r10wps --stage thor', 'A=(run --profile "$PROF" --stage thor')
sub("S4-filled-dir", '$OUTROOT/r10wps_filled/$C12/$ARM.argv.json', '$OUTROOT/r10s3_filled/$C12/$ARM.argv.json')
sub("S5-stage-record", '$OUTROOT/r10wps_stage_record.json', '$OUTROOT/r10s3_stage_record_$ARM.json', n=2)
sub("S6-say-tag", 'say() { echo "[r10wps-prelaunch:$MODE:$ARM] $*"; }', 'say() { echo "[r10s3-prelaunch:$MODE:$ARM] $*"; }')
sub("S6-manifest-comment", "(generated by r10wps_prelaunch.sh; sourced ONCE by the supervisor)", "(generated by r10s3_prelaunch.sh; sourced ONCE by the supervisor)")
sub("S7-usage-1", 'usage: r10wps_prelaunch.sh [--dry-run] bind|gate|fire --code DIR --commit SHA40 [--arm nt-r10wps-s0]  (no env: the argv carries its labels and weight as literals)"; exit 2; }',
    'usage: r10s3_prelaunch.sh [--dry-run] bind|gate|fire --code DIR --commit SHA40 [--arm nt-r10s3h-s<N>|nt-r10s3f-s<N>]  (env R10S3_STR_LABELS, R10S3_STR_LABELS_MD5; R10-F also R10S3_HIER_CONST, R10S3_HIER_CONST_MD5)"; exit 2; }')
sub("S7-usage-2", '*) echo "usage: r10wps_prelaunch.sh [--dry-run] bind|gate|fire --code DIR --commit SHA40 [--arm nt-r10wps-s0]"; exit 2;;',
    '*) echo "usage: r10s3_prelaunch.sh [--dry-run] bind|gate|fire --code DIR --commit SHA40 [--arm nt-r10s3h-s<N>|nt-r10s3f-s<N>]"; exit 2;;')

# S8: the tree must not be another arm's (R10-BEV's nt/launch_tree, or any launch_tree_r10* that is not S3's own launch_tree_r10s3_*)
sub_block("S8-code-not-another-arms-tree", "# R10-WPS (W9): R10-BEV trains from", 'e.g. $NT/launch_tree_r10wps_${COMMIT:0:12}"',
          '''# R10-S3 (S8): R10-BEV trains from $NT/launch_tree and R10-WPS / R10-SCR from $NT/launch_tree_r10wps_* / launch_tree_r10scr_* (their supervisors re-read code from them): an S3 tree there would
# replace a running arm's code. The S3 tree is $NT/launch_tree_r10s3_<c12>. Compared after resolving symlinks / trailing slashes.
CODE_R="$(readlink -f "$CODE" 2>/dev/null || echo "$CODE")"; CODE_R="${CODE_R%/}"; BEV_TREE_R="$(readlink -f "$NT/launch_tree" 2>/dev/null || echo "$NT/launch_tree")"; BEV_TREE_R="${BEV_TREE_R%/}"
{ [ "${CODE%/}" != "$NT/launch_tree" ] && [ "$CODE_R" != "$BEV_TREE_R" ]; } || die "--code resolves to R10-BEV's tree $NT/launch_tree: use a separate tree, e.g. $NT/launch_tree_r10s3_${COMMIT:0:12}"
case "$(basename "$CODE_R")" in launch_tree_r10s3*) ;; launch_tree_r10*) die "--code resolves to another arm's tree ($CODE_R; R10-WPS / R10-SCR / R10-BEV): use a separate tree, e.g. $NT/launch_tree_r10s3_${COMMIT:0:12}";; esac''')

# S9: the WPS dose step is replaced by (1) the open-values refusal (gate, fire), (2) the @@FILL step, (3) the arm / feed / pinned-md5 checks
s9 = r'''# R10-S3 (S9): (1) in gate and fire, REFUSE while any of the five open launch_gate values is None in THIS tree (bind may run: its records bind the argv sha only); (2) fill a COPY of the committed argv
# (the @@FILL markers from the environment; the git file is never written; an existing copy must be byte-identical: a bound argv is never rewritten); (3) the copy must be this arm's (feed, run dir).
# Verdicts are read from values / marker lines, never from $?.
mkdir -p "$WORK" "$(dirname "$ARGV")" 2>/dev/null
S3_OPEN="$(pyval 'import sys; sys.path.insert(0, sys.argv[1] + "/stack/scripts"); import launch_gate as L; o = [n for n, v in (("R10S3_ADMITTED_S2", L.R10S3_ADMITTED_S2), ("_R10S3_PREREG_BLOB", L._R10S3_PREREG_BLOB), ("_R10S3_COST_CAP", L._R10S3_COST_CAP), ("_R10S3_STR_LABELS_MD5", L._R10S3_STR_LABELS_MD5), ("_R10S3_HIER_CONST_MD5", L._R10S3_HIER_CONST_MD5)) if v is None and (n != "_R10S3_HIER_CONST_MD5" or "r10s3f" in sys.argv[2])]; print(" ".join(o) if o else "ALLSET")' "$CODE" "$ARM" 2>/dev/null)"
[ -n "$S3_OPEN" ] || die "could not read the five S3 values from $CODE/stack/scripts/launch_gate.py"
case "$MODE" in gate|fire) [ "$S3_OPEN" = ALLSET ] || die "launch_gate.py in $CODE still has OPEN S3 value(s): $S3_OPEN (the MM / the PI close them by a reviewed code change; this kit never guesses one)";; esac
S3_PINS=""; case "$MODE" in gate|fire) S3_PINS="$(pyval 'import sys; sys.path.insert(0, sys.argv[1] + "/stack/scripts"); import launch_gate as L; print(L._R10S3_STR_LABELS_MD5, L._R10S3_HIER_CONST_MD5)' "$CODE" 2>/dev/null)";; esac
STR_PIN="${S3_PINS%% *}"; CONST_PIN="${S3_PINS##* }"
FILLPY='import json, os, re, sys
git, out, arm = sys.argv[1], sys.argv[2], sys.argv[3]
raw = open(git, encoding="utf-8", newline="").read()
names = sorted(set(re.findall(r"@@FILL:([a-z0-9_]+)@@", raw)))
need = {"r10_str_labels", "r10_str_labels_md5"} | ({"r10_hier_const", "r10_hier_const_md5"} if "r10s3f" in arm else set())
envmap = {"r10_str_labels": "R10S3_STR_LABELS", "r10_str_labels_md5": "R10S3_STR_LABELS_MD5", "r10_hier_const": "R10S3_HIER_CONST", "r10_hier_const_md5": "R10S3_HIER_CONST_MD5"}
bad = []
if need - set(names):
    bad.append("the committed argv lacks the marker(s) " + str(sorted(need - set(names))))
if "r10s3h" in arm and {"r10_hier_const", "r10_hier_const_md5"} & set(names):
    bad.append("the R10-H argv carries the const-table markers")
vals = {}
for n in names:
    e = envmap.get(n, "R10S3_FILL_" + n.upper())
    v = os.environ.get(e, "")
    if not v:
        bad.append("env " + e + " is empty or unset (marker " + n + ")")
    elif n.endswith("_md5") and not re.fullmatch(r"[0-9a-f]{32}", v):
        bad.append("env " + e + " is not a 32-digit lower-case md5")
    elif re.search(r"[\"\\\s]", v):
        bad.append("env " + e + " holds a quote, backslash or whitespace")
    else:
        vals[n] = v
if bad:
    print("FILL-REFUSED: " + "; ".join(bad))
    sys.exit(0)
for n, v in vals.items():
    raw = raw.replace("@@FILL:" + n + "@@", v)
toks = json.loads(raw)["argv"]
left = [t for t in toks if "@@FILL" in t or t.startswith("PENDING")]
if left:
    print("FILL-REFUSED: the filled argv still carries " + str(left))
    sys.exit(0)
if os.path.exists(out) and open(out, "rb").read() != raw.encode("utf-8"):
    print("FILL-REFUSED: " + out + " exists and differs from the fresh fill: a bound argv is never rewritten (use a new commit)")
    sys.exit(0)
os.makedirs(os.path.dirname(out), exist_ok=True)
open(out, "w", encoding="utf-8", newline="").write(raw)
print("ZZR10S3FILL-OKZZ filled=" + ",".join(sorted(vals)))'
pyval "$FILLPY" "$ARGV_GIT" "$ARGV" "$ARM" > "$WORK/fill_argv.txt" 2>&1
[ "$(grep -c '^ZZR10S3FILL-OKZZ' "$WORK/fill_argv.txt")" = 1 ] || die "the S3 argv fill refused: $(tr -d '\r' < "$WORK/fill_argv.txt" | grep -v '^$' | head -4 | cut -c1-400 | tr '\n' ' ')"
[ -f "$ARGV" ] || die "no filled argv at $ARGV"
[ "$(argv_get --r10-hier-feed)" = "$FEED" ] || die "the argv's --r10-hier-feed is '$(argv_get --r10-hier-feed)', not '$FEED' (the $ARM arm)"
[ "$(basename "$(argv_get --out)")" = "$ARM" ] || die "the argv's --out '$(argv_get --out)' is not this arm's run directory $ARM"
case "$MODE" in gate|fire)
  [ "$(argv_get --r10-str-labels-md5)" = "$STR_PIN" ] || die "the filled --r10-str-labels-md5 '$(argv_get --r10-str-labels-md5)' is not launch_gate._R10S3_STR_LABELS_MD5 '$STR_PIN' (the gate would refuse it)"
  if [ "$FEED" = const ]; then [ "$(argv_get --r10-hier-const-md5)" = "$CONST_PIN" ] || die "the filled --r10-hier-const-md5 '$(argv_get --r10-hier-const-md5)' is not launch_gate._R10S3_HIER_CONST_MD5 '$CONST_PIN'"; fi;;
esac
say "fill OK: $(grep '^ZZR10S3FILL-OKZZ' "$WORK/fill_argv.txt" | tr -d '\r'); argv copy $ARGV sha256=$(sha256sum "$ARGV" | cut -c1-16); open S3 values: $S3_OPEN"
'''
sub_block("S9-open-values-and-fill", "# R10-WPS (W8): NO @@FILL markers", '''say "dose OK: --w-r10-wps=$WPS_W == _R10W_DOSE_CAL; argv copy $ARGV sha256=$(sha256sum "$ARGV" | cut -c1-16)"\n''', s9)

sub("S10-comment", "# R10-WPS (W10): the argv's two code-config paths", "# R10-S3 (inherited from R10-WPS W10): the argv's two code-config paths")

# S11: the WPS label md5 lines -> the S3 stores' md5 lines (against the PINNED md5); S12 defines the helper
sub_block("S11-store-md5-lines", '  LPW="$(argv_get --r10-wps-labels)"\n', '''  else pf PF-SKIP "md5--r10-wps-labels:store-not-on-this-box"; fi\n''', "  s3_store_lines >> \"$PF\"\n")
sub("S12-helper-functions", "\nneed CODE COMMIT\n", r'''
# R10-S3 (S12): the stores' md5 lines, judged against the PINNED md5s of launch_gate (not just the argv's): real mode always, dry mode only where the file exists (Thor).
s3_md5_line() { local nm="$1" P="$2" PIN="$3" M
  if [ "$DRY" != 1 ] || [ -e "$P" ]; then M="$(md5sum "$P" 2>/dev/null | cut -c1-32)"; [ "${#M}" = 32 ] && [ "$M" = "$PIN" ] && echo "PF-OK md5--$nm" || echo "PF-FAIL md5--$nm:${M:-missing}-pin-$PIN"
  else echo "PF-SKIP md5--$nm:store-not-on-this-box"; fi; }
s3_store_lines() { s3_md5_line r10-str-labels "$(argv_get --r10-str-labels)" "$STR_PIN"; if [ "$FEED" = const ]; then s3_md5_line r10-hier-const "$(argv_get --r10-hier-const)" "$CONST_PIN"; fi; }
need CODE COMMIT
''')
sub("S13-md5-note", "    : # r10-wps labels md5: checked above (dry and real)", "    : # r10 store md5s: checked above (dry and real, against the pinned md5s)")
sub("S14-dry-note", "v9 md5s, r10-wps label md5, A1 ckpt", "v9 md5s, A1 ckpt")

# S15: R10-F only after R10-H's PASS token for the same commit; the stores re-checked at fire
sub("S15-H-before-F", '  [ -s "$TOK" ] || die "no PASS token at $TOK"\n', r'''  [ -s "$TOK" ] || die "no PASS token at $TOK"
  # R10-S3 (S15): SPEC order, H first. R10-F is never fired before R10-H's PASS token exists for THIS commit (and, for real, reads PASS).
  if [ "$FEED" = const ]; then HTOK="$OUTROOT/gate_${C12}_nt-r10s3h-s${ARM##*-s}/PASS_$C12.json"
    [ -s "$HTOK" ] || die "R10-F before R10-H: no R10-H PASS token at $HTOK (SPEC order: R10-H first, same commit)"
    if [ "$DRY" != 1 ]; then [ "$(pyval 'import json,sys; print(json.load(open(sys.argv[1])).get("verdict","NONE"))' "$HTOK")" = PASS ] || die "the R10-H token $HTOK does not read PASS"; fi; fi
  S3_BAD="$(s3_store_lines | grep '^PF-FAIL' | head -3 | tr '\n' ' ')"; [ -z "$S3_BAD" ] || die "a store's md5 differs from the pinned one: $S3_BAD"
''')

# S16 (MM 2026-12-14): the post-run zero-gradient gate's allow list is DERIVED for the arm by zerograd_allow_from_gate.py (its own profile + its own filled argv). Inheriting A1's (R4) was wrong twice: it exempts the six
# strategic groups R10-H re-opens, so an untrained strategic layer would pass silently; and it lacks R10-F's two dead-by-design groups, so R10-F would end with ZEROGRAD_FAIL. Derived before the dry exit: a dry fire runs it.
sub("S16a-zerograd-derive", '  if [ "$DRY" = 1 ]; then say "DRY: verify $TOK; stage R1 + R2;', r'''  ZGL="$(cd "$CODE" && PYTHONPATH="$CODE/stack" "$PY" "$CODE/stack/scripts/zerograd_allow_from_gate.py" --profile "$PROF" --argv "$ARGV" --extra 'core\.decoder\.r8_rc_gate::rc-is-None guard, as in A1 (MM 2026-10-26)' --emit bash 2>"$WORK/zg_allow.err" 9>&- 200>&-)" || die "zerograd_allow_from_gate.py failed for $PROF ($WORK/zg_allow.err)"
  case "$ZGL" in *$'\n'*) die "the derived ZEROGRAD_ALLOW is more than one line";; ZEROGRAD_ALLOW=\(*\)) ;; *) die "the derived ZEROGRAD_ALLOW is not one ZEROGRAD_ALLOW=(...) line";; esac
  if [ "$DRY" = 1 ]; then say "DRY: $ZGL"; say "DRY: verify $TOK; stage R1 + R2;''')
sub("S16b-zerograd-dry-note", "manifest $ENVF + A1 ZEROGRAD_ALLOW;", "manifest $ENVF + the derived ZEROGRAD_ALLOW above;")
sub_block("S16c-zerograd-manifest", "  # R4: the post-run zero-grad gate's allow list = A1's own", 'to inherit (R4)"\n', '''  # R4 (S16): the post-run zero-gradient gate's allow list is the one derived above for THIS arm, never A1's
  printf '%s\\n' "$ZGL" >> "$ENVF"
''')

# no executable r10wps / WPS leftover may survive outside comments
code_lines = "\n".join(l for l in s.split("\n") if not l.lstrip().startswith("#"))
if not SKIP:
    for bad in ("--profile r10wps", "PROFILES[\"r10wps\"]", "R10W_", "WPS_", "--r10-wps", "r10wps_filled", "r10wps_stage", "nt-r10wps-s0", "ARM=nt-r10wps"):
        assert bad not in code_lines, f"leftover {bad!r} in executable lines"
if a.check:
    cur = open(a.out, encoding="utf-8", newline="").read() if os.path.exists(a.out) else None
    if cur != s:
        print(f"CHECK-FAILED: {a.out} is not the generator's output (edits applied: {len(EDITS)})")
        sys.exit(1)
    sys.exit(0)
open(a.out, "w", encoding="utf-8", newline="").write(s)
print("edits:", ", ".join(EDITS))
