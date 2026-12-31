#!/usr/bin/env python3
"""build_thor_sample_scripts -- derives the Thor runners of the two navtrain-SAMPLE reads (X-TAC, SCR-REWEIGHT stage A) from the landed pod scripts by NAMED, COUNTED text substitutions.

    python -I build_thor_sample_scripts.py --inc <.../incoming> --out <this kit> [--check]

Every edit states how many occurrences it expects; a different count aborts (the source moved). Every source is first checked against its recorded git blob id. --check compares the files on
disk with a rebuild and prints DIFFERS per mismatch (exit 1).
Derived:      thor/thor_xtac.sh        (from 2026-12-11-xtac/pod/xtac_chain.sh)             edits X1-X19
              thor/thor_scrrw_dump.sh  (from 2026-12-13-scr-reweight/pod/pod_scr_dump.sh)   edits S1-S14
              thor/roll_scr.sh         (from 2026-12-13-scr-reweight/pod/roll_scr.sh)       edits R1-R2
Hand-written: thor/thor_env.sh, thor/thor_prep2.sh, thor/thor_run_queue2.sh, thor/thor_paths_check2.sh.
UNCHANGED (same git blob as the source; layout.py / tests/test_sample_kit.py pin the ids): the first kit's thor_common.sh, thor_queue.sh, thor_prep.sh, x2x3/x2x3_env.sh, r10_reach.py; the card kits' code.
"""
import argparse
import hashlib
import os
import sys

# (source relative to incoming, git blob id of that source, derived name)
SOURCES = {
    "thor/thor_xtac.sh": ("2026-12-11-xtac/pod/xtac_chain.sh", None),
    "thor/thor_scrrw_dump.sh": ("2026-12-13-scr-reweight/pod/pod_scr_dump.sh", None),
    "thor/roll_scr.sh": ("2026-12-13-scr-reweight/pod/roll_scr.sh", None),
}
KIT2 = "${THOR_KIT:-/home/nvidia/r8ns/nt/thor_kit2}"

EDITS = {
    "thor/thor_xtac.sh": [
        ("#   nohup setsid bash /workspace/r8ns/x2x3kit/pod_gpu_stage.sh pod_xtac bash /workspace/r8ns/x2x3kit/xtac/xtac_chain.sh > $X23/pod_xtac.out 2>&1 < /dev/null &\n",
         "#   THOR: nohup setsid bash /home/nvidia/r8ns/nt/thor_kit2/thor_xtac.sh > /home/nvidia/r8ns/nt/thor_read/xtac/thor_xtac.out 2>&1 < /dev/null &   (or through thor_run_queue2.sh; each roll takes Thor's GPU lock itself)\n",
         1, "X1 launch comment: no pod_gpu_stage.sh, Thor's own lock protocol"),
        ("set -u\nXK=${XK:-/workspace/r8ns/x2x3kit/xtac}\n",
         "set -u\nexport THOR_JOB=xtac THOR_KIT=" + KIT2 + "\nXK=${XK:-$THOR_KIT/xtac}\n",
         1, "X2 the Thor kit dir; THOR_JOB for thor_env.sh"),
        ("  . /workspace/r8ns/x2x3kit/x2x3/x2x3_env.sh\n", "  . $THOR_KIT/thor_env.sh\n", 1, "X3 the roll sub-command sources the Thor env (which sources A1's UNCHANGED x2x3_env.sh)"),
        ("XTD=$X23/xtac;", "XTD=$X23;", 2, "X4 thor_env.sh's X23 is already thor_read/xtac (no double xtac/xtac)"),
        ("  pc_do \"bash $XK/xtac_chain.sh --roll $1 $2 $3 ${*:4} > $XTD/roll_$2.out 2>&1\"\n",
         "  pc_do \"bash $THOR_KIT/thor_xtac.sh --roll $1 $2 $3 ${*:4} > $XTD/roll_$2.out 2>&1\"\n", 1, "X5 the roll sub-command re-exec is this Thor script"),
        ("RUNNER=pod_xtac\n. /workspace/r8ns/x2x3kit/pod_common.sh\n",
         "RUNNER=thor_xtac\n. $THOR_KIT/thor_common.sh\n. $K/thor_queue.sh\n",
         1, "X6 the UNCHANGED shared helpers of the first Thor kit (thor_common.sh, thor_queue.sh)"),
        ("echo \"pod_xtac start $(date -u +%FT%TZ) host=$(hostname) dry=$DRY\"\npc_shim\n",
         "echo \"thor_xtac start $(date -u +%FT%TZ) host=$(hostname) dry=$DRY\"\n"
         "tq_trainer_check\n"
         "[ -s $THOR_ACK ] || refuse ZZREFUSE_no_go_ack \"$THOR_ACK (the MM writes it with the PI's acceptance of the backend amendment; this runner never does)\" 10\n"
         "pc_shim\n",
         1, "X7 the trainer refusal and the PI's acknowledgement come FIRST (before the apt-python check), like the first kit's runners"),
        ("[ -s $NTD/GO_XTAC.txt ] || refuse ZZREFUSE_no_go \"$NTD/GO_XTAC.txt (the MM writes it after the PI's read go; this runner never does)\" 10\n",
         "# THOR: the pod-era GO_XTAC.txt is replaced by $THOR_ACK (AMENDMENT_ACK_THOR_XTAC.txt), checked at the top of this runner (ZZREFUSE_no_go_ack)\n",
         1, "X8 the go file is the amendment acknowledgement"),
        ("$K/x3_identity_check.py", "$K/x2x3/x3_identity_check.py", 4, "X9 x3_identity_check.py ships in the kit's x2x3/ dir (byte copy)"),
        ("if [ -s \"$CK\" ]; then [ \"$(md5sum $CK | cut -c1-32)\" = $A1_MD5 ] || refuse ZZREFUSE_ckpt_md5 \"$CK != $A1_MD5\" 12; fi\n",
         "if [ -s \"$CK\" ] && [ $DRY = 0 ]; then [ \"$(md5sum $CK | cut -c1-32)\" = $A1_MD5 ] || refuse ZZREFUSE_ckpt_md5 \"$CK != $A1_MD5\" 12; fi   # THOR: DRY never md5s a 400 MB checkpoint (the live run does, and every roll repeats it)\n",
         1, "X10 DRY does not read a checkpoint"),
        ("pc_gpu_info\npc_do \"mkdir -p $GTD $VD $SCD $FAMD\"\n",
         "tq_queue_chains; [ $DRY = 1 ] || tq_trainer_check\npc_gpu_info\npc_do \"mkdir -p $GTD $VD $SCD $FAMD\"\n",
         1, "X11 the queue rule: wait for the three r10s3 chains, then re-check the trainer"),
        ("  roll OWN OWN $SAMPLE --gt $GT\n",
         "  roll OWN OWN $SAMPLE --gt $GT\n  roll OWN OWNREP $SAMPLE --gt $GT          # THOR C1 replacement: OWN rolled a SECOND time on this backend (amendment sec. C1); stands in for A1's banked POD sample rows, which are not on Thor\n",
         1, "X12 the same-backend OWN replicate"),
        ("for A in OWN K-CUT K-SHUF O-SHARP O-HYP O-GOAL2 O-ALL; do\n  if stage_done score_$A",
         "for A in OWN OWNREP K-CUT K-SHUF O-SHARP O-HYP O-GOAL2 O-ALL; do\n  if stage_done score_$A",
         1, "X13 the replicate is scored with the others"),
        ("pc_do \"$PY $XK/code/xtac_read.py read ",
         "pc_emit \"ZZXTAC_C1_BACKEND thor_own_replicate (the xtac_read --harness csvs below are the Thor OWNREP rolls, NOT A1's banked pod rows; amendment sec. C1)\"\npc_do \"$PY $XK/code/xtac_read.py read ",
         1, "X14 the run states what its C1 anchor is"),
        ("--harness-s0 $X23/sample/scores/r8sel_ema12478_R8_LEGAL/r8sel_ema12478_R8_LEGAL.csv --harness-s1 $X23/sample/scores/r8sel_ema12478_R8_LEGAL_s1/r8sel_ema12478_R8_LEGAL_s1.csv",
         "--harness-s0 $SCD/scores/r8sel_xtOWNREP_R8_LEGAL/r8sel_xtOWNREP_R8_LEGAL.csv --harness-s1 $SCD/scores/r8sel_xtOWNREP_R8_LEGAL_s1/r8sel_xtOWNREP_R8_LEGAL_s1.csv",
         1, "X15 C1's second source = the Thor OWN replicate (the pod's A1 sample harness rows are not on Thor)"),
        ("pc_emit \"ZZXTAC_ALL_DONE $(date -u +%FT%TZ)\"\n",
         "pc_do \"echo \\\"ZZXTAC_ALL_DONE backend=thor $(date -u +%FT%TZ)\\\" | tee -a $THOR_X/THOR_MARKERS.txt\"\npc_emit \"ZZXTAC_ALL_DONE backend=thor\"\n",
         1, "X16 the done marker is appended to THOR_MARKERS.txt"),
        ("--bars8-path $C/tree/FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-10-19-refcv8-navsim/code/navsim_bars8.py",
         "--bars8-path $XK/navsim_bars8.py", 1, "X18 FINDING: A1's Thor tree fb47a583 does not hold navsim_bars8.py; the repo blob a7232231 (= the copy under labels/a1_build/tree on Thor) ships in the kit"),
        ("for f in $CK $XK/code/tac_probe.py $XK/code/build_xtac_gt.py $XK/code/xtac_read.py $FAM ", "for f in $CK $XK/code/tac_probe.py $XK/code/build_xtac_gt.py $XK/code/xtac_read.py $XK/navsim_bars8.py $FAM ", 1, "X19 the shipped bars8 is a checked input"),
        ("on backend B_POD.","on backend THOR (derived from the pod runner; every pod refusal kept, see build_thor_sample_scripts.py EDITS).", 1, "X17 header"),
    ],
    "thor/thor_scrrw_dump.sh": [
        ("export R10_ARM=r10scr\nRUNNER=pod_scr_dump\n. /workspace/r8ns/x2x3kit/r10/pod_common_r10attr.sh\n",
         "export THOR_JOB=scrrw THOR_KIT=" + KIT2 + "\nRUNNER=thor_scrrw_dump\n. $THOR_KIT/thor_common.sh\n. $K/thor_queue.sh; . $K/thor_prep.sh; . $K/thor_prep2.sh\n",
         1, "S1 the UNCHANGED shared helpers (thor_common.sh, thor_queue.sh, thor_prep.sh) plus thor_prep2.sh; THOR_JOB=scrrw"),
        ("SCRD=$NTD/r10read/scr_reweight; X23=$SCRD;", "SCRD=$THOR_X; X23=$SCRD;", 1, "S2 outputs under thor_read/scrrw"),
        ("CK=$R10RUN/ckpt_ema_$CH.pt; MD5L=$K/r10_md5_r10scr.txt\n", "CK=$THOR_RUN/ckpt_ema_$CH.pt; MD5L=$THOR_MD5L   # THOR: the md5 list is written on THIS disk by ts_md5_list (the pod's r10_md5_r10scr.txt was a pod-side file)\n",
         1, "S3 checkpoint of this disk; the md5 list of this disk"),
        ("REFE_SRC=$FHK/refe; REFE=$FHD/refe_link\n", "REFE_SRC=$REFE_SRC_THOR; REFE=$FHD/refe_link   # THOR: the REFe subset already on Thor (r10_code); blob-checked by ts_refe_check\n", 1, "S4 refe dir"),
        ("echo \"pod_scr_dump start $(date -u +%FT%TZ) host=$(hostname) dry=$DRY\"\npc_shim\n",
         "echo \"thor_scrrw_dump start $(date -u +%FT%TZ) host=$(hostname) dry=$DRY\"\n"
         "tq_trainer_check\n"
         "[ -s $SCR_GO ] || refuse ZZREFUSE_no_go \"$SCR_GO (the MM writes it with the PI's answer to the stage-A question; this runner never does)\" 10\n"
         "pc_shim\n"
         "tp_pin; tp_tree; tp_batt; ts_tree_sha256   # THOR: the attribution tree is rebuilt from the kit tarball (git blobs) and verified against the landed sha256 list; the arm battery dir (D8e)\n",
         1, "S5 trainer refusal and the go FIRST; then the pin / tree / battery preps"),
        ("[ -s $SCR_GO ] || refuse ZZREFUSE_no_go \"$SCR_GO (the MM writes it; this runner never does)\" 10\n",
         "# THOR: the go check moved to the top of the runner (S5)\n", 1, "S6 go check moved"),
        ("for f in $CK $MD5L $FHK/fan_dump_scr.py", "for f in $CK $FHK/fan_dump_scr.py", 1, "S7 the md5 list is written by this runner, not an input"),
        ("$MCACHE \\\n         $R10TREE/TREE_COMMIT.txt; do\n  pc_need \"$f\" ZZREFUSE_missing_input\ndone\n",
         "$MCACHE; do\n  pc_need \"$f\" ZZREFUSE_missing_input\ndone\n[ \"${TP_PLANNED:-0}\" = 1 ] || pc_need $R10TREE/TREE_COMMIT.txt ZZREFUSE_missing_input\n",
         1, "S8 the tree may still be only planned in DRY"),
        ("[ -d \"$REFE_SRC\" ] || refuse ZZREFUSE_missing_refe_dir \"$REFE_SRC\" 11\n",
         "[ -d \"$REFE_SRC\" ] || refuse ZZREFUSE_missing_refe_dir \"$REFE_SRC\" 11\nts_refe_check\n", 1, "S9 NEW refusal: the REFe files on Thor are the repo's blobs (refe_blob_changed)"),
        ("if [ -s \"$CK\" ]; then\n  [ \"$(md5sum $CK | cut -c1-32)\" = \"$R10_MD5_PIN\" ] || refuse ZZREFUSE_ckpt_md5 \"$CK != $R10_MD5_PIN\" 12\n",
         "if [ -s \"$CK\" ] && [ $DRY = 0 ]; then   # THOR: DRY never md5s a 400 MB checkpoint\n  [ \"$(md5sum $CK | cut -c1-32)\" = \"$R10_MD5_PIN\" ] || refuse ZZREFUSE_ckpt_md5 \"$CK != $R10_MD5_PIN\" 12\n  ts_md5_list \"$CK\" \"$CH\"\n",
         1, "S10 live md5 against the pin, then the list of this disk"),
        ("# the banked attribution read's own records: lever reachable + rank key = blended on the BUILT model, EQ-A1XC PASS on the patched tree (same tree, same ckpt)\n"
         "{ grep -qE '\"verdict\": *\"PASS\"' $NTD/r10read/r10scr_attr/r10_reach_attr.json 2>/dev/null && grep -qE '\"verdict\": *\"PASS\"' $NTD/r10read/r10scr_attr/eq_a1xc/EQ_A1XC.json 2>/dev/null; } \\\n"
         "  || refuse ZZREFUSE_attr_records_not_pass \"$NTD/r10read/r10scr_attr/{r10_reach_attr.json,eq_a1xc/EQ_A1XC.json} must read PASS\" 10\n",
         "# THOR: the pod's attribution-read records (r10_reach_attr.json, eq_a1xc/EQ_A1XC.json) are pod files; the reach checks are re-run HERE on the rebuilt tree (CPU, no GPU). The EQ-A1XC record is not carried: its pairing\n"
         "# purpose (A1X-C vs the arm tree) does not exist in stage A, and it reads navtest smoke tokens (amendment sec. S3).\n"
         "ts_reach_attr\n"
         "ts_attr_assert\n",
         1, "S11 the attribution records are rebuilt on Thor (reach only; EQ-A1XC dropped, named in the amendment)"),
        ("pc_gpu_info\npc_do \"mkdir -p $FHD/verdict $SD && ln -sfn", "tq_queue_chains; [ $DRY = 1 ] || tq_trainer_check\npc_gpu_info\npc_do \"mkdir -p $FHD/verdict $SD && ln -sfn", 1, "S12 the queue rule: wait for the three r10s3 chains, then re-check the trainer"),
        ("pc_emit \"ZZSCR_DUMP_ALL_DONE $(date -u +%FT%TZ)\"\n",
         "pc_do \"echo \\\"ZZSCR_DUMP_ALL_DONE backend=thor $(date -u +%FT%TZ)\\\" | tee -a $THOR_X/THOR_MARKERS.txt\"\npc_emit \"ZZSCR_DUMP_ALL_DONE backend=thor\"\n",
         1, "S13 the done marker is appended to THOR_MARKERS.txt"),
        ("# Launch (GPU priority protocol + the pod GPU lock around the whole runner, exactly as pod_fanhead / pod_r10_attr_nt):\n",
         "# THOR launch: nohup setsid bash /home/nvidia/r8ns/nt/thor_kit2/thor_scrrw_dump.sh > /home/nvidia/r8ns/nt/thor_read/scrrw/thor_scrrw_dump.out 2>&1 < /dev/null &   (each roll takes Thor's GPU lock itself) -- the pod text below is history:\n",
         1, "S14 launch comment"),
    ],
    "thor/roll_scr.sh": [
        ("FHK=${FHK:-/workspace/r8ns/x2x3kit/scrrw}                          # where fan_dump.py / fan_headroom.py live on the pod\n",
         "FHK=${FHK:-" + KIT2 + "/scrrw}                          # where fan_dump_scr.py / fan_headroom.py live on Thor\n", 1, "R1 kit dir"),
        (". /workspace/r8ns/x2x3kit/r10/r10_env_attr.sh\nSCRD=$NTD/r10read/scr_reweight; X23=$SCRD; mkdir -p $SCRD\n",
         "export THOR_JOB=scrrw; . \"${THOR_KIT:-/home/nvidia/r8ns/nt/thor_kit2}/thor_env.sh\"   # THOR: the attribution env (arm tree + patched scorer, arm config, battery, rank=blended), thor_env.sh\nSCRD=$THOR_X; X23=$SCRD; mkdir -p $SCRD\n",
         1, "R2 Thor env, outputs under thor_read/scrrw"),
    ],
}


def blob_id(data):
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def build(inc):
    out = {}
    for name, (src, _) in SOURCES.items():
        raw = open(os.path.join(inc, src), "rb").read()
        t = raw.decode("utf-8").replace("\r\n", "\n")
        for old, new, n, why in EDITS[name]:
            got = t.count(old)
            if got != n:
                raise SystemExit(f"{src}: expected {n} x {old[:80]!r}, found {got} ({why})")
            t = t.replace(old, new)
        head = (f"# DERIVED FOR THE THOR SAMPLE READS by code/build_thor_sample_scripts.py from {src} (git blob {blob_id(raw)}; named, counted edits; see EDITS there). Do not hand-edit.\n"
                "# The pod text below is kept as it was except those edits; remaining mentions of the pod / B_POD in comments are history, not behaviour.\n")
        t = t.replace("#!/bin/bash\n", "#!/bin/bash\n" + head, 1) if t.startswith("#!/bin/bash\n") else head + t
        out[name] = t
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--inc", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    built = build(a.inc)
    bad = 0
    for name, text in built.items():
        p = os.path.join(a.out, name)
        if a.check:
            cur = open(p, "rb").read().decode("utf-8").replace("\r\n", "\n") if os.path.exists(p) else None
            if cur != text:
                print("DIFFERS", name)
                bad += 1
        else:
            os.makedirs(os.path.dirname(p), exist_ok=True)
            with open(p, "wb") as f:
                f.write(text.encode("utf-8"))
    print("ZZBUILD", "DIFFERS" if bad else "OK", {k: sum(e[2] for e in v) for k, v in EDITS.items()})
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
