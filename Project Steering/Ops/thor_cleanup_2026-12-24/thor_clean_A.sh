#!/bin/bash
# Thor clean-up 2026-12-24, part A: only exact copies of content that is on GitHub (every file checked by git blob id). PI request of 2026-12-24.
# Each folder is checked again: same number of files as at the checksum pass, nothing written since. Restore: git archive <commit> stack taniteval, or MANIFEST_A.tsv.gz (path, blob id).
LOG=/home/nvidia/r8ns/nt/DELETIONS_MM_2026-12-08.log; REF=/home/nvidia/hact/thor_files.start; DRY=${DRY:-1}; F=0
del() { local p="${1:?}" n="${2:?}" b="${3:?}"; case "$p" in /home/nvidia/*/*|/home/nvidia/gate_*|/home/nvidia/r8fix_cand) ;; *) echo "REFUSED $p"; return;; esac
  [ -e "$p" ] || { echo "absent $p"; return; }
  [ "$(find "$p" -type f | wc -l)" = "$n" ] || { echo "KEPT (file count changed) $p"; return; }
  [ -z "$(find "$p" -type f -newer $REF -print -quit)" ] || { echo "KEPT (written since) $p"; return; }
  if lsof +D "$p" >/dev/null 2>&1; then echo "KEPT (open) $p"; return; fi
  F=$((F+b)); [ "$DRY" = 0 ] || { echo "would delete $p $n files $b bytes"; return; }
  rm -r -- "${p:?}" && echo "$(date -u +%FT%TZ) MM-HAct rm $p $n files $b bytes: identical to GitHub (blob ids checked), PI request 2026-12-24 free Thor space" | tee -a $LOG; }
del '/home/nvidia/eqcheck_2317/tree_post' 863 26374144
del '/home/nvidia/eqcheck_2317/tree_pre' 781 24625152
del '/home/nvidia/gate_2f40f900cfa9/CAND' 3596 433762304
del '/home/nvidia/gate_2f40f900cfa9/TIP' 3593 433623040
del '/home/nvidia/gate_516a19924ad4/CAND' 3892 448749568
del '/home/nvidia/gate_516a19924ad4/TIP' 3892 448749568
del '/home/nvidia/gate_bc2816862b8c/CAND' 4051 456622080
del '/home/nvidia/gate_bc2816862b8c/TIP' 4051 456601600
del '/home/nvidia/gate_c95768b47b21/CAND' 4051 456585216
del '/home/nvidia/gate_c95768b47b21/TIP' 4051 456585216
del '/home/nvidia/gate_f5190e75ae91/CAND' 3420 425013248
del '/home/nvidia/gate_f5190e75ae91/TIP' 3422 425095168
del '/home/nvidia/gate_fb47a583763f/CAND' 4053 456687616
del '/home/nvidia/gate_fb47a583763f/TIP' 4051 456622080
del '/home/nvidia/msa_2358/tree' 844 23277568
del '/home/nvidia/r8fix_cand' 4051 456593408
del '/home/nvidia/r8ns/fanceil/tree' 1626 39772160
del '/home/nvidia/r8ns/mapft/launch_tree' 3284 468570112
del '/home/nvidia/r8ns/mapft/launch_tree_aside_211830' 3282 468570112
del '/home/nvidia/r8ns/mapft/launch_tree_aside_225358' 3167 464064512
del '/home/nvidia/r8ns/mapft/launch_tree_aside_233744' 3168 464191488
del '/home/nvidia/r8ns/mapft/suite_32005adc2e9a/CAND' 4160 510660608
del '/home/nvidia/r8ns/mapft/suite_32005adc2e9a/TIP' 4158 510619648
del '/home/nvidia/r8ns/mapft/suite_7e14cad33969/CAND' 4367 528642048
del '/home/nvidia/r8ns/mapft/suite_7e14cad33969/TIP' 4367 528637952
del '/home/nvidia/r8ns/mapft/suite_8cd806724ffa/CAND' 4368 528785408
del '/home/nvidia/r8ns/mapft/suite_8cd806724ffa/TIP' 4367 528642048
del '/home/nvidia/r8ns/mapft/suite_a0c93c8497b9/CAND' 4368 528793600
del '/home/nvidia/r8ns/mapft/suite_a0c93c8497b9/TIP' 4368 528785408
del '/home/nvidia/r8ns/nt/scratch/gbo_nt_optB/tree' 3226 465051648
del '/home/nvidia/r8ns/perc2plan/ref/tree' 1626 39772160
del '/home/nvidia/r8ns/r9c1/tree' 1170 60076032
del '/home/nvidia/r8ns/r9e1/delta_23fbf8f7e2b1/FIX' 3526 483258368
del '/home/nvidia/r8ns/r9e1/delta_23fbf8f7e2b1/OVL' 3196 223850496
del '/home/nvidia/r8ns/r9e1/launch_tree_box' 3343 470843392
del '/home/nvidia/r8ns/r9e1/launch_tree_frozen_209837c186d0' 3535 475840512
del '/home/nvidia/r8ns/r9e1/launch_tree_p' 3228 466075648
del '/home/nvidia/r8ns/r9e1/probe_t1_warp/t1h_tree' 3479 473538560
del '/home/nvidia/r8ns/r9e1/rectree_10294bc202c6/launch_tree' 3636 477483008
del '/home/nvidia/r8ns/r9e1/tree' 1166 59965440
del '/home/nvidia/r8ns/r9e1/tree_speed' 1166 59969536
del '/home/nvidia/r8ns/r9e2/launch_tree' 3638 476778496
del '/home/nvidia/r8ns/r9e2/launch_tree_aside_033150' 3625 476643328
del '/home/nvidia/r8ns/r9e2/launch_tree_aside_141135' 3498 471642112
del '/home/nvidia/r8ns/r9e2/suite_429086acdf8d/CAND' 4913 553664512
del '/home/nvidia/r8ns/r9e2/suite_429086acdf8d/TIP' 4465 534634496
del '/home/nvidia/r8ns/r9e3/launch_tree' 3649 476917760
del '/home/nvidia/r8ns/r9e3/read_tree_10f780de90ba_e3' 3934 486973440
del '/home/nvidia/r8ns/r9e3/rectree_a49c964032cd/launch_tree' 3646 477609984
del '/home/nvidia/r8ns/r9e3/rectree_ed5a10adda3b/launch_tree' 3651 477675520
del '/home/nvidia/r8ns/r9w/launch_tree' 3190 464433152
del '/home/nvidia/r8ns/r9w/launch_tree_aside_223829' 3302 469983232
del '/home/nvidia/r8ns/r9w/suite_882dab34de70/CAND' 4393 530972672
del '/home/nvidia/r8ns/r9w/suite_882dab34de70/TIP' 4393 530964480
del '/home/nvidia/r8ns/r9w/suite_e0f28b0609eb/CAND' 4397 531210240
del '/home/nvidia/r8ns/r9w/suite_e0f28b0609eb/TIP' 4393 530968576
del '/home/nvidia/r9gclk/tree' 409 40497152
del '/home/nvidia/refcv6_run/1df35031db' 3060 408944640
del '/home/nvidia/refcv6_run/5798f56f0a' 3037 407015424
del '/home/nvidia/refcv6_run/9cc6ace6ad' 2947 405581824
del '/home/nvidia/refcv6_run/a8e5ab1ccc' 2948 405606400
del '/home/nvidia/refcv6_run/d014ff2fd6' 2943 406024192
del '/home/nvidia/refcv6_run/fa43d9c5ce' 2938 403333120
del '/home/nvidia/refcv7_post/rl/tree' 3016 407875584
del '/home/nvidia/r8ns/r9e3/gate3/mm_d1/git.git' 44 9672724480
del '/home/nvidia/gate_2f40f900cfa9.tar' 1 403460096
del '/home/nvidia/gate_516a19924ad4.tar' 1 402694144
del '/home/nvidia/gate_bc2816862b8c.tar' 1 403521536
del '/home/nvidia/gate_c95768b47b21.tar' 1 402817024
del '/home/nvidia/gate_f5190e75ae91.tar' 1 402755584
del '/home/nvidia/refcv8_run/gate_fb47a583763f.tar' 1 403615744
echo "TOTAL $F bytes DRY=$DRY"
