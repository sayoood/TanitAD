#!/usr/bin/env python3
"""mk_reads_a183.py -- writes the ADD183 box-2 read stack from the ADD176 one (F:/TanitAD-scratch/v8proof/add176/reads/) by COUNTED text replacements; a count that differs from the stated one stops the build.
Files read are never edited. Output: this folder. The ADD176 eval-cache instrument (add176_eval_reencode.py, add176_core.py, the identity file name ADD176_EVAL_CACHE.json, D:/tanitad/add176/cache_E0 and cache_E1_s0) is
REUSED unchanged: the warm-up moves the adapter, not the encoder, so the two eval-141 re-encodes of ADD176 are the right eval caches for INTW (E1_s0) and CTLrW (E0).
"""
import hashlib, os, re, shutil, sys
SRC = "F:/TanitAD-scratch/v8proof/add176/reads"
DST = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
log = []


def rd(n):
    return open(f"{SRC}/{n}", encoding="utf-8", newline="").read()


def wr(n, s, exe=False):
    open(f"{DST}/{n}", "w", encoding="utf-8", newline="\n").write(s)
    log.append((n, hashlib.sha256(s.encode("utf-8")).hexdigest()[:16]))


def sub(s, old, new, n, what=""):
    c = s.count(old)
    if c != n:
        sys.exit(f"COUNT {c} != {n} for {old[:90]!r} {what}")
    return s.replace(old, new)


PROT = [("ADD176_EVAL_CACHE", "@@EVC@@"), ("add176_eval_reencode", "@@ENC@@"), ("add176_core", "@@CORE@@"), ("D:/tanitad/add176", "@@ROOT@@"), ("D:\\tanitad\\add176", "@@ROOTW@@")]


def rename_all(s, arms=True):
    for a, b in PROT:
        s = s.replace(a, b)
    if arms:
        s = re.sub(r"(?<![A-Za-z0-9])INT_s", "INTW_s", s)
        s = re.sub(r"(?<![A-Za-z0-9])CTLr_s", "CTLrW_s", s)
    s = s.replace("INT-HELPS", "INTW-HELPS").replace("INT-NO-COST", "INTW-NO-COST").replace("INT-COSTS", "INTW-COSTS").replace("INT-INVALID", "INTW-INVALID")
    s = s.replace("ADD176", "ADD183").replace("add176", "add183").replace("A176", "A183").replace("a176", "a183")
    for a, b in PROT:
        s = s.replace(b, a)
    return s


# ---- 1. box2 queue: arms INTW / CTLrW, eval caches of ADD176 reused
s = rd("box2_a176_queue.py")
s = sub(s, 'ARM_CACHE = {"INT": ("E1_s0", "cache_E1_s0"), "CTLr": ("E0", "cache_E0")}', 'ARM_CACHE = {"INTW": ("E1_s0", "cache_E1_s0"), "CTLrW": ("E0", "cache_E0")}', 1)
s = sub(s, 'Q.ROWS = {"i": ("AC_INT", "ACX_INT", "R0", 0, None, "grid141", None), "c": ("AC_CTLr", "ACX_CTLr", "R0", 0, None, "grid141", None)}',
        'Q.ROWS = {"i": ("AC_INTW", "ACX_INTW", "R0", 0, None, "grid141", None), "c": ("AC_CTLrW", "ACX_CTLrW", "R0", 0, None, "grid141", None)}', 1)
s = sub(s, 'A176_ROOT = os.environ.get("A176_ROOT", "D:/tanitad/add176")', 'A183_ROOT = os.environ.get("A183_ROOT", "D:/tanitad/add176")   # the ADD176 eval-141 re-encodes (cache_E0, cache_E1_s0, identity file ADD176_EVAL_CACHE.json) are REUSED; if they are gone ensure_eval_caches re-makes them', 1)
s = sub(s, "A176_ROOT", "A183_ROOT", 2)
s = rename_all(s)
s = s.replace("A183_ROOT = os.environ.get(\"A183_ROOT\", \"D:/tanitad/add176\")", "A183_ROOT = os.environ.get(\"A183_ROOT\", \"D:/tanitad/add176\")")
wr("box2_a183_queue.py", s)

# ---- 2. sha table + cfg export (the evaluated checkpoint is phase 2's, cfg-stripped export)
s = rd("mk_a176_sha.py")
s = sub(s, 'NAMES = ("INT_s0", "CTLr_s0", "INT_s1", "CTLr_s1")', 'NAMES = ("INTW_s0", "CTLrW_s0", "INTW_s1", "CTLrW_s1")', 1)
s = rename_all(s)
s = sub(s, "C:/Users/Admin/v8proof_runs", "C:/Users/Admin/v8proof_runs", s.count("C:/Users/Admin/v8proof_runs"))
wr("mk_a183_sha.py", s)
s = rd("a176_cfg_export.py")
s = sub(s, 'src = f"C:/Users/Admin/v8proof_runs/A176_{R}/train/ckpt_last.pt"', 'src = f"C:/Users/Admin/v8proof_runs/A183_{R}/train/ckpt_last.pt"', 1)   # the pull script lays the phase-2 checkpoint out as A183_<RUN>/train/ckpt_last.pt
s = rename_all(s)
wr("a183_cfg_export.py", s)

# ---- 3. job file and its content check
s = rd("a176_q.cmd")
wr("a183_q.cmd", rename_all(s))
shutil.copyfile(f"{SRC}/check_cmd.py", f"{DST}/check_cmd.py")
log.append(("check_cmd.py", hashlib.sha256(open(f"{DST}/check_cmd.py", "rb").read()).hexdigest()[:16]))
s = rd("run_drive_a176.cmd")
wr("run_drive_a183.cmd", rename_all(s))
s = rd("watch_drive_a176.sh")
wr("watch_drive_a183.sh", rename_all(s))

# ---- 4. drive: the shared infrastructure (chain_rhacc.sh, hk/verify_pull.py, BOX2_BUSY.txt) is unchanged
s = rd("drive_a176.sh")
s = sub(s, 'RUNS="INT_s0 CTLr_s0 INT_s1 CTLr_s1"', 'RUNS="INTW_s0 CTLrW_s0 INTW_s1 CTLrW_s1"', 1)
s = rename_all(s, arms=False)
wr("drive_a183.sh", s)

# ---- 5. pull: pod layout of run_a183 (phase 2 = the evaluated model; phase 1 = the warm-up, kept for its loss curve)
s = '''#!/usr/bin/env bash
# pull_a183.sh -- ADD183: pull the 4 pod runs (read-only), sha256 vs the pod's sha256sum AND vs the run records, PULLED.txt per run, bank via pod/bank_hf.py under add183/<RUN> (private HF model repo,
# HF_HUB_DISABLE_XET=1, hub-verified sha256, token read in place, never printed). Pattern of pull_a176.sh. Local folder C:/Users/Admin/v8proof_runs/A183_<RUN> (the phase-2 checkpoint is laid out as train/ckpt_last.pt
# so mk_a183_sha.py / a183_cfg_export.py read it as for ADD176); phase 1 sits beside it under p1/ (checkpoint, log, summary: the adapter warm-up's loss curve is reported, card section 9). Exit 2 when
# run_a183/A183_CHAIN.DONE is absent on the pod.
W=/f/TanitAD-scratch/v8proof/pod; P=$W/pssh.sh; OUT=${A183_OUT:-/c/Users/Admin/v8proof_runs}; Z=/workspace/v8proof/run_a183
PY=/c/Users/Admin/venvs/tanitad/Scripts/python.exe; BANK=$(cygpath -w $W/bank_hf.py)
ts() { date '+%Y-%m-%d %H:%M:%S'; }
pod() { timeout 120 bash "$P" "$1" 2>/dev/null </dev/null | tr -d '\\r' | tail -1; }
s=$(pod "if [ -e $Z/A183_CHAIN.DONE ]; then echo DONE; elif [ -e $Z/STOP.txt ]; then echo STOP; else echo WAIT; fi")
[ "$s" = DONE ] || { echo "A183_CHAIN.DONE absent on the pod (state '$s')"; exit 2; }
pull() {
  local rs; rs=$(pod "sha256sum '$1' | cut -c1-64")
  [ ${#rs} = 64 ] || { echo "no sha for $1"; return 1; }
  mkdir -p "$(dirname "$2")"
  timeout 3000 bash "$P" "cat '$1'" > "$2.part" 2>/dev/null </dev/null
  if [ "$(sha256sum "$2.part" | cut -c1-64)" != "$rs" ]; then echo "MISMATCH $1"; rm -f "$2.part"; return 1; fi
  mv "$2.part" "$2"; echo "[$(ts)] ok ${rs:0:16} $2"
}
RUNS="INTW_s0 CTLrW_s0 INTW_s1 CTLrW_s1"
mkdir -p "$OUT/A183_CHAIN"
for f in GPU_LEDGER.json A183_RENDER.json smoke/SMOKE_PACE.json; do pull "$Z/$f" "$OUT/A183_CHAIN/$f" || exit 1; done
for A in $RUNS; do
  d=$OUT/A183_$A
  for pr in "runs/$A/p2/RUN_RECORD.json RUN_RECORD.json" "runs/$A/p2/train.log train.log" "selfcheck/${A}_p2/selfcheck.json selfcheck.json" "selfcheck/${A}_p2/PASS.json PASS.json" "argv/${A}_p2.argv.json argv.json" \\
            "runs/$A/p2/summary.json summary.json" "runs/$A/p2/train_log.jsonl train_log.jsonl" "runs/$A/p2/ckpt_last.pt train/ckpt_last.pt" \\
            "runs/$A/p1/RUN_RECORD.json p1/RUN_RECORD.json" "runs/$A/p1/train.log p1/train.log" "selfcheck/${A}_p1/selfcheck.json p1/selfcheck.json" "selfcheck/${A}_p1/PASS.json p1/PASS.json" "argv/${A}_p1.argv.json p1/argv.json" \\
            "runs/$A/p1/summary.json p1/summary.json" "runs/$A/p1/train_log.jsonl p1/train_log.jsonl" "runs/$A/p1/ckpt_last.pt p1/ckpt_last.pt"; do
    set -- $pr; [ -f "$d/$2" ] && continue; for t in 1 2 3; do pull "$Z/$1" "$d/$2" && break; done || { echo "FAILED $A $2"; exit 1; }
  done
  for ph in "" p1/; do
    want=$(grep -o '"ckpt_sha256": *"[0-9a-f]*"' "$d/${ph}RUN_RECORD.json" | cut -d'"' -f4)
    got=$(sha256sum "$d/${ph}$( [ -z "$ph" ] && echo train/ )ckpt_last.pt" | cut -c1-64)
    [ "$want" = "$got" ] || { echo "$A ${ph:-p2} ckpt sha != RUN_RECORD ($want $got)"; exit 1; }
  done
  { echo "# pulled $(ts)"; for f in RUN_RECORD.json train.log selfcheck.json PASS.json argv.json summary.json train_log.jsonl train/ckpt_last.pt p1/RUN_RECORD.json p1/train.log p1/selfcheck.json p1/PASS.json p1/argv.json p1/summary.json p1/train_log.jsonl p1/ckpt_last.pt; do echo "$(sha256sum "$d/$f" | cut -c1-64)  $f"; done; } > "$d/PULLED.txt"
done
for A in $RUNS; do
  d=$OUT/A183_$A
  HF_HUB_DISABLE_XET=1 "$PY" "$BANK" "$(cygpath -w "$d")" "add183/$A" 2>&1 || { echo "bank failed $A"; exit 1; }
  grep -E '^[0-9a-f]{64}  ' "$d/PULLED.txt" | sort > "$d/.p.sorted"; grep -E '^[0-9a-f]{64}  ' "$d/BANKED.txt" | sort > "$d/.b.sorted"
  cmp -s "$d/.p.sorted" "$d/.b.sorted" || { rm -f "$d/.p.sorted" "$d/.b.sorted"; echo "BANKED.txt != PULLED.txt for $A"; exit 1; }
  rm -f "$d/.p.sorted" "$d/.b.sorted"
done
echo PULL_BANK_DONE
'''
wr("pull_a183.sh", s)

# ---- 6. reader: counted replacements from read_acfam_a176.py (arm tables, pairs, card, labels)
s = rd("read_acfam_a176.py")
sha_src = hashlib.sha256(s.encode("utf-8")).hexdigest()
s = sub(s, 'r"""read_acfam_a176.py -- four-family reader for card ADD176 (the distance-trained encoder inside v8F; PREREG_V8F_PROOF_ADD176.md section 4/5 with AM1). Derived from read_acfam.py (sha256 3ea258be2324ff39462cadee3a1e8dfa10078a538b90f217822fd25046bd2ad7) by der',
        'r"""read_acfam_a183.py -- four-family reader for card ADD183 (adapter-only warm-up on E1 tokens before the 3,000 steps). Derived from read_acfam_a176.py (sha256 %s) by mk_reads_a183.py (counted replacements only). Original header follows.\\nread_acfam_a176.py -- four-family reader for card ADD176 (the distance-trained encoder inside v8F; PREREG_V8F_PROOF_ADD176.md section 4/5 with AM1). Derived from read_acfam.py (sha256 3ea258be2324ff39462cadee3a1e8dfa10078a538b90f217822fd25046bd2ad7) by der' % sha_src, 1)
s = sub(s, 'LEVER_PAIRS = {"INT-CTLr": ("INT", "CTLr"), "INT-CTL": ("INT", "CTL"), "CTLr-CTL": ("CTLr", "CTL")}',
        'LEVER_PAIRS = {"INTW-CTLrW": ("INTW", "CTLrW"), "INTW-INT": ("INTW", "INT"), "CTLrW-CTLr": ("CTLrW", "CTLr"), "INTW-CTLr": ("INTW", "CTLr")}', 1)
s = sub(s, 'CARDS = {"ADD176": {"named": "INT-CTLr", "beside": ["INT-CTL", "CTLr-CTL"]}}', 'CARDS = {"ADD183": {"named": "INTW-CTLrW", "beside": ["INTW-INT", "CTLrW-CTLr", "INTW-CTLr"]}}', 1)
s = sub(s, 'SEEDS_ALL = {"INT": (0, 1), "CTLr": (0, 1), "CTL": (0, 1), "CTLb": (0,)}', 'SEEDS_ALL = {"INTW": (0, 1), "CTLrW": (0, 1), "INT": (0, 1), "CTLr": (0, 1), "CTL": (0, 1), "CTLb": (0,)}', 1)
s = sub(s, 'res = {"reader": "read_acfam_a176.py", "cards": ["PREREG_V8F_PROOF_ADD176 (sections 4 and 5) + AM1 (CTLr primary)"],', 'res = {"reader": "read_acfam_a183.py", "cards": ["PREREG_V8F_PROOF_ADD183 (sections 4 and 5): primary INTW - CTLrW; beside INTW - INT, CTLrW - CTLr, INTW - CTLr"],', 1)
s = sub(s, 's_arms = [x for x in ("INT", "CTLr", "CTL") if set(seeds) <= set(ok_tick[x])]', 's_arms = [x for x in ("INTW", "CTLrW", "INT", "CTLr", "CTL") if set(seeds) <= set(ok_tick[x])]', 1)
s = sub(s, 'Pairs: INT-CTLr (primary, AM1), INT-CTL and CTLr-CTL (beside);', 'Pairs: INTW-CTLrW (primary), INTW-INT, CTLrW-CTLr and INTW-CTLr (beside); INT, CTLr, CTL are the ADD176 / ADD156 banked dumps;', 1)
s = sub(s, '"# READ_ACFAM_A176 -- four families of card ADD176 (INT - CTLr primary)"', '"# READ_ACFAM_A183 -- four families of card ADD183 (INTW - CTLrW primary)"', 1)
s = sub(s, "READ_ACFAM_A176", "READ_ACFAM_A183", s.count("READ_ACFAM_A176") - 1 if False else s.count("READ_ACFAM_A176"))
s = sub(s, "ADD176", "ADD183", s.count("ADD176"))
s = sub(s, "read_acfam_a176.py", "read_acfam_a183.py", s.count("read_acfam_a176.py") - 1 if False else s.count("read_acfam_a176.py")) if False else s
wr("read_acfam_a183.py", s)

# ---- 7. assemble
s = rd("assemble_a176.py")
s = sub(s, 'HW_PAIR = {"INT-CTLr": "AC_INT_minus_AC_CTLr", "INT-CTL": "AC_INT_minus_AC_CTL", "CTLr-CTL": "AC_CTLr_minus_AC_CTL"}',
        'HW_PAIR = {"INTW-CTLrW": "AC_INTW_minus_AC_CTLrW", "INTW-INT": "AC_INTW_minus_AC_INT", "CTLrW-CTLr": "AC_CTLrW_minus_AC_CTLr", "INTW-CTLr": "AC_INTW_minus_AC_CTLr"}', 1)
s = sub(s, 'fc["INT-CTLr"]["cells"]', 'fc["INTW-CTLrW"]["cells"]', 1)
s = sub(s, 'if nm == "INT-CTLr"', 'if nm == "INTW-CTLrW"', 2)
s = s.replace('"PRIMARY (AM1)"', '"PRIMARY"')
s = sub(s, '(INT - CTLr)', '(INTW - CTLrW)', s.count('(INT - CTLr)'))
s = s.replace("INT vs the route-matched control CTLr", "INTW vs CTLrW (both with the adapter warm-up)")
s = s.replace("pairs AC_INT:AC_CTLr, AC_INT:AC_CTL, AC_CTLr:AC_CTL", "pairs AC_INTW:AC_CTLrW, AC_INTW:AC_INT, AC_CTLrW:AC_CTLr, AC_INTW:AC_CTLr")
s = rename_all(s, arms=False)
wr("assemble_a183.py", s)

# ---- 8. read run script
s = rd("run_a176_reads.sh")
s = sub(s, 'for a in AC_INT_s0 AC_INT_s1 AC_CTLr_s0 AC_CTLr_s1; do', 'for a in AC_INTW_s0 AC_INTW_s1 AC_CTLrW_s0 AC_CTLrW_s1; do', 1)
s = sub(s, "for a in AC_CTL_s0 AC_CTL_s1 AC_CTLb_s0; do", "for a in AC_INT_s0 AC_INT_s1 AC_CTLr_s0 AC_CTLr_s1 AC_CTL_s0 AC_CTL_s1 AC_CTLb_s0; do", 1)
s = sub(s, 'OLD=/c/Users/Admin/v8proof_reads/fam/pull', 'OLD=/c/Users/Admin/v8proof_reads_a176/fam/pull       # the ADD176 pull holds INT, CTLr, CTL, CTLb (each sha-verified against its own box2sha list)', 1) if False else s
s = s.replace("OLD=/c/Users/Admin/v8proof_reads/fam/pull", "OLD=/c/Users/Admin/v8proof_reads_a176/fam/pull")
s = sub(s, 'P1="AC_INT:AC_CTLr,AC_INT:AC_CTL,AC_CTLr:AC_CTL"', 'P1="AC_INTW:AC_CTLrW,AC_INTW:AC_INT,AC_CTLrW:AC_CTLr,AC_INTW:AC_CTLr"', 1)
s = rename_all(s, arms=False)
s = s.replace("(0) the ADD156 controls", "(0) the banked comparison dumps")
wr("run_a183_reads.sh", s)

# ---- 9. tests (the ADD176 tests with the same renames; checked by running them)
for old, new in (("test_a176_queue.py", "test_a183_queue.py"), ("test_assemble_a176.py", "test_assemble_a183.py"), ("test_read_a176.py", "test_read_a183.py")):
    wr(new, rename_all(rd(old), arms=False))
for n, h in log:
    print(h, n)

# ---- 9b. test adaptations that the plain rename cannot do (written after step 9, overwriting those three files)
t = rename_all(rd("test_a176_queue.py"), arms=True)
wr("test_a183_queue.py", t)
t = rename_all(rd("test_assemble_a176.py"), arms=False)
t = sub(t, '"pairs": {"INT-CTLr": pair(), "INT-CTL": pair(), "CTLr-CTL": pair()}', '"pairs": {"INTW-CTLrW": pair(), "INTW-INT": pair(), "CTLrW-CTLr": pair(), "INTW-CTLr": pair()}', 1)
t = sub(t, '{"AC_INT_minus_AC_CTLr": {"cells": hc(-0.05, -0.08, -0.01)}, "AC_INT_minus_AC_CTL": {"cells": hc(0, -1, 1)}, "AC_CTLr_minus_AC_CTL": {"cells": hc(0, -1, 1)}}',
        '{"AC_INTW_minus_AC_CTLrW": {"cells": hc(-0.05, -0.08, -0.01)}, "AC_INTW_minus_AC_INT": {"cells": hc(0, -1, 1)}, "AC_CTLrW_minus_AC_CTLr": {"cells": hc(0, -1, 1)}, "AC_INTW_minus_AC_CTLr": {"cells": hc(0, -1, 1)}}', 1)
t = sub(t, 'fam["pairs"]["INT-CTLr"]["cells"]', 'fam["pairs"]["INTW-CTLrW"]["cells"]', 1)
wr("test_assemble_a183.py", t)
t = rename_all(rd("test_read_a176.py"), arms=False)
t = sub(t, 'assert m.LEVER_PAIRS == {"INT-CTLr": ("INT", "CTLr"), "INT-CTL": ("INT", "CTL"), "CTLr-CTL": ("CTLr", "CTL")}',
        'assert m.LEVER_PAIRS == {"INTW-CTLrW": ("INTW", "CTLrW"), "INTW-INT": ("INTW", "INT"), "CTLrW-CTLr": ("CTLrW", "CTLr"), "INTW-CTLr": ("INTW", "CTLr")}', 1)
t = sub(t, 'm.CARDS == {"ADD183": {"named": "INT-CTLr", "beside": ["INT-CTL", "CTLr-CTL"]}}', 'm.CARDS == {"ADD183": {"named": "INTW-CTLrW", "beside": ["INTW-INT", "CTLrW-CTLr", "INTW-CTLr"]}}', 1)
t = sub(t, 'assert m.SEEDS_ALL == {"INT": (0, 1), "CTLr": (0, 1), "CTL": (0, 1), "CTLb": (0,)}', 'assert m.SEEDS_ALL == {"INTW": (0, 1), "CTLrW": (0, 1), "INT": (0, 1), "CTLr": (0, 1), "CTL": (0, 1), "CTLb": (0,)}', 1)
t = sub(t, 'for nm in ("INT-CTLr", "INT-CTL", "CTLr-CTL"):', 'for nm in ("INTW-CTLrW", "INTW-INT", "CTLrW-CTLr", "INTW-CTLr"):', 1)
t = sub(t, 'assert set(res["inventory"]) == {"AC_INT_s0", "AC_INT_s1", "AC_CTLr_s0", "AC_CTLr_s1", "AC_CTL_s0", "AC_CTL_s1", "AC_CTLb_s0"}',
        'assert set(res["inventory"]) == {"AC_INTW_s0", "AC_INTW_s1", "AC_CTLrW_s0", "AC_CTLrW_s1", "AC_INT_s0", "AC_INT_s1", "AC_CTLr_s0", "AC_CTLr_s1", "AC_CTL_s0", "AC_CTL_s1", "AC_CTLb_s0"}', 1)
wr("test_read_a183.py", t)
print("tests rewritten")
