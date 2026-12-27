#!/bin/bash
# H-HACT2-1 on Thor, detached. run_h2.sh ARM [ARM ...]: per arm gate -> training -> picks on D and R1. Arms: W/C (with / without imagination), P/Q (the same pair without the levels' free correction), M/N (P/Q without the planning loss), G/H (M/N that also learn the room a plan leaves to road users), D/K (M/N on the drive the car makes of a plan), E (G on that drive), R/U (M/N with mirrored, turned and moved training scenes and dropout), S (M with the scenes only), V (M with dropout only), L/Y (M/N that also read the pictures of 1.0 and 1.5 s ago), T/B (go on from M for two passes: the picture encoder learns, too / its twin with the encoder as published), Z/A (T/B with the simulated scenes as a third pack), X (B with the first twenty archives of them); a = small, f = all scenes; seed 0 or 1. Resumable; gives the machine back when YIELD appears. Shares the GPU with my own data job only.
. /home/nvidia/hact/env.sh
C=$(cat ${COMMIT_FILE:-$H/COMMIT}); C12=${C:0:12}; TREE=$H/tree_$C12; WT=$(cat $H/WANT_$C12); S=$TREE/stack/scripts; G=$H/gate; W2=$H/work2; R=$H/runs2; I=$W2/infer; TAP=$(cat $H/TAP_H2); CE=$W2/p1/cells.npy; CX=$W2/px/cells.npy; ENC=/home/nvidia/tanit-astra-research/models/dinov3_l; START=$R/young_Mf0_7779.pt
export PYTHONPATH=$TREE/stack HACT_LABEL_PYTHON=$LPY HACT_LABEL_CODE=$R10RL_IN_PDM_CODE_DIR HACT_METRIC_CACHE=$MC OMP_NUM_THREADS=3 PYTHONDONTWRITEBYTECODE=1
say() { echo "$(date -u +%FT%TZ) $*"; }
stop() { say "$1"; exit ${2:-1}; }
[ -s $H/GO_HACT2_20261225.txt ] || stop ZZHACT2_NO_GO
until [ -s $G/G-SUITE_$C12.json ]; do grep -qs "ZZHACT_SUITE_END rc [^0]" $H/suite_h2.out && stop "ZZHACT2_FAIL suite"; sleep 20; done
grep -q '"status": "PASS"' $G/G-SUITE_$C12.json || stop "ZZHACT2_FAIL suite record"
mkdir -p $G $R $I; say "ZZHACT2_RUN start commit $C12 arms $*"
argv() { $PY - "$@" <<PY
import json, sys
n = sys.argv[1]; fut, say, hum, sel = {"W": ("imagined", "free", "0.01", "1.0"), "C": ("copy", "free", "0.01", "1.0"), "P": ("imagined", "factors", "0.0", "1.0"), "Q": ("copy", "factors", "0.0", "1.0"), "M": ("imagined", "factors", "0.0", "0.0"), "N": ("copy", "factors", "0.0", "0.0"), "G": ("imagined", "factors", "0.0", "0.0"), "H": ("copy", "factors", "0.0", "0.0"), "D": ("imagined", "factors", "0.0", "0.0"), "K": ("copy", "factors", "0.0", "0.0"), "E": ("imagined", "factors", "0.0", "0.0"), "R": ("imagined", "factors", "0.0", "0.0"), "U": ("copy", "factors", "0.0", "0.0"), "S": ("imagined", "factors", "0.0", "0.0"), "V": ("imagined", "factors", "0.0", "0.0"), "L": ("imagined", "factors", "0.0", "0.0"), "Y": ("copy", "factors", "0.0", "0.0"), "T": ("imagined", "factors", "0.0", "0.0"), "B": ("imagined", "factors", "0.0", "0.0"), "Z": ("imagined", "factors", "0.0", "0.0"), "A": ("imagined", "factors", "0.0", "0.0"), "X": ("imagined", "factors", "0.0", "0.0"), "O": ("imagined", "factors", "0.0", "0.0"), "I": ("imagined", "factors", "0.0", "0.0"), "J": ("imagined", "factors", "0.0", "0.0"), "F": ("imagined", "factors", "0.0", "0.0")}[n[0]]; room = n[0] in "GHE"; path = "driven" if n[0] in "DKE" else "drawn"; lay, drop = n[0] in "RUS", n[0] in "RUV"; knows = lambda k: '"%s"' % k in open("$S/hact2_train.py", encoding="utf-8").read(); joint, own_space = n[0] == "J" or n[:2] == "Fj", n[0] == "F"; full = n[1] == "f" or own_space; old = n[0] in "LY"; o = "_o" if old else ""; o = ".h" + n[2] if n[0] == "O" else o; packs = f"$W2/pack2_train{o}.npz" + (f",$W2/pack2_x{o}.npz" if full else "")
assert knows("mirror") or not (lay or drop); assert knows("path") or path == "drawn"; eyes, on, sim = n[0] in "TZJF", n[0] in "TBZAXOIJF", n[0] in "ZAX"; first = n[0] == "X"; packs += (",$W2/pack2_e.npz" if first else ",$W2/pack2_s.npz") if sim else ""; assert not sim or "only_pictures" in open("$S/hact2_train.py", encoding="utf-8").read(); assert knows("eye_rank") or not on; assert knows("truth") or n[0] not in "OI"; assert full or not on; assert knows("w_spread") or not own_space; assert knows("cams") or not joint; assert knows("older") or not old      # an older tree cannot build these arms
json.dump(["--packs", packs, "--cells", "$CE" + (",$CX" if full else "") + ((",$W2/ps/cells.npy" if eyes else ",$W2/pec/cells.npy" if first else ",$W2/psc/cells.npy") if sim else ""), "--out", "$R/" + n, "--yield-file", "$YF", "--future", fut, "--say", say, "--d", "160", "--wm-depth", "2", "--enc-depth", "4", "--p-cmd", "0.05", "--p-dir", "0.05", "--p-hum", hum, "--base-drop", "0.5", "--w-sel", sel, "--w-haz", "0.2",
  "--w-occ", "0.5", "--w-jepa", "0.1", "--w-goal", "0.1", "--w-ref", "0.05", "--w-sig", "0.0005", "--w-idm", "1.0", *(["--path", path] if knows("path") else []), *(["--mirror", "0.5" if lay else "0.0", "--turn", "10.0" if lay else "0.0", "--shift", "2.0" if lay else "0.0", "--drop", "0.1" if drop else "0.0"] if knows("mirror") else []), *(["--older", "2" if old else "0"] if knows("older") else []), *(["--eye-rank", "32" if eyes else "0", "--eye-blocks", "8" if eyes else "0", "--eye-lr", "0.0001" if eyes else "0.0", "--start", "8c01f5a718fb17e8" if on else "none", "--start-file", "$START" if on else "none", "--weights", "$ENC" if eyes else "none"] if knows("eye_rank") else []), *(["--truth", "1" if n[0] == "O" else "0", "--soft", "0.8" if n[0] == "I" else "0.0", "--soft-file", "$W2/soft_Of.npz" if n[0] == "I" else "none"] if knows("truth") else []), *(["--cams", "0.5" if joint else "0.0", "--w-far", "0.05" if joint else "0.0", "--w-man", "0.05" if joint else "0.0", "--p-goal", "0.0", "--own", "16" if joint else "0", "--levels", "$W2/lev/lev_train.npz,$W2/lev/lev_x.npz" if joint else "none", "--own-pack", "$W2/own/train/own_train.npz" if joint else "none"] if knows("cams") else []), *(["--w-spread", "0.002" if own_space else "0.0"] if knows("w_spread") else []), "--ahead", "corners" if room else "middle", "--w-gap", "0.2" if room else "0.0", "--tap", "$TAP", "--seed", n[2], "--passes", "2" if on else "8" if full else "10", "--batch", "32", "--k-top", "16", "--k-rand", "32",
  "--lr", "0.0002" if on else "0.0003", "--wd", "0.02", "--warmup", "300", "--clip", "1.0", "--ema", "0.999", "--precision", "bf16", "--device", "cuda"], open("$G/argv_h2-" + n + ".json", "w"))
PY
}
eyes() { # eyes <arm>: the pictures of D, of the comparison scenes and of R1 as this run's own encoder gives them (its model reads no others)
  local n=$1 q o e; e=$(sha256sum $R/$n/final.pt | cut -c1-16)
  for q in p1 p_r1; do o=$W2/${q}_$n; mkdir -p $o; [ $q = p1 ] && cp $W2/p1/frames.json $o/
    grep -qs "\"eyes\": \"$e\"" $o/state.json && [ "$($PY -c "import json; s=json.load(open('$o/state.json')); print(s['n']==s['done'])")" = True ] && continue
    $PY $S/hact2_data.py feats --out $o --weights $ENC --tap $TAP --eyes $R/$n/final.pt $([ $q = p_r1 ] && echo --r1) > $W2/log/feats_${q}_$n.log 2>&1; grep -q ZZH2_FEATS_DONE $W2/log/feats_${q}_$n.log || { tail -n 3 $W2/log/feats_${q}_$n.log; stop "ZZHACT2_FAIL pictures $n $q"; }
    say "ZZHACT2_EYES $n $q $(tail -n 1 $W2/log/feats_${q}_$n.log)"; done; }
inf() { # inf <arm> <set> <out> [flags]
  local n=$1 s=$2 o=$3 c=$CE p=$2; shift 3; [ ${n:0:1} = O ] && set -- "$@" --knows; [ $s = r1s0 ] && c=$W2/p_r1/cells.npy
  [[ ${n:0:1} = [LY] ]] && { p=${s}_o; [ $s = r1s0 ] && c=$W2/p_r1b/cells.npy; }                                          # packs that name the older pictures; R1 with all four of its own
  [[ ${n:0:1} = [TZ] ]] && { c=$W2/p1_$n/cells.npy; [ $s = r1s0 ] && c=$W2/p_r1_$n/cells.npy; }
  local v=o; [ ${n:1:1} = f ] && v=$(cat $H/VIEWS_H2 2>/dev/null || echo o); [ "$v" = o ] || set -- "$@" --views $v      # the full arms look at a scene in as many layouts as the card's bar 4 says
  [ -s $I/${n}_$o.npz ] || $PY $S/hact2_read.py infer --run $R/$n --pack $W2/pack2_$p.npz --cells $c --out $I/${n}_$o.npz "$@" >> $W2/log/infer_h2.log 2>&1 || { tail -n 5 $W2/log/infer_h2.log; stop "ZZHACT2_FAIL infer $n $o"; }; }
for n in "$@"; do f="$G/PASS_${C12}_h2-$n.json"; case ${n:0:1} in [ZA]) export HACT_METRIC_CACHE=$W2/mc_s;; X) export HACT_METRIC_CACHE=$W2/mc_e;; *) export HACT_METRIC_CACHE=$MC;; esac      # the folder that also holds the scoring caches of the simulated scenes the gate scores again (sim_rescore.sh)
  if [ ! -e $R/$n/final.pt ]; then
    [ -e $YF ] && stop ZZHACT2_YIELD 7
    if [ ! -s $f ]; then argv $n; $PY $S/hact2_gate.py run --profile h2-$n --argv-file $G/argv_h2-$n.json --tree $TREE --commit $C --want-tree $WT --suite $G/G-SUITE_$C12.json --out $G --tap $TAP --weights $ENC > $G/gate_h2-$n.log 2>&1
      say "$(grep ZZHACTGATE $G/gate_h2-$n.log | tail -n 1 | cut -c1-900)"; [ -s $f ] || stop "ZZHACT2_FAIL gate refused $n"; fi
    mkdir -p $R/$n; $PY $S/hact2_gate.py exec --pass-file $f --argv-file $G/argv_h2-$n.json >> $R/$n/train.log 2>&1; rc=$?
    [ $rc = 7 ] && stop ZZHACT2_YIELD 7
    [ -e $R/$n/final.pt ] || { tail -n 5 $R/$n/train.log; stop "ZZHACT2_FAIL training $n rc $rc"; }
    say "ZZHACT2_ARM $n $(tail -n 1 $R/$n/train.log | cut -c1-300)"
  fi
  [[ ${n:0:1} = [TZ] ]] && eyes $n
  inf $n d d; inf $n r1s0 r1s0
  for l in O T S; do inf $n d d_off$l --off $l; done; [[ ${n:0:1} = [WPMGDERSVLTBZAXOI] ]] && { inf $n d d_copy --future copy; inf $n d d_swap --future swap
    [ -s $W2/wm_$n.json ] || $PY $S/hact2_read.py wm --run $R/$n --pack $W2/pack2_d$([[ ${n:0:1} = [LY] ]] && echo _o).npz --cells $([[ ${n:0:1} = [TZ] ]] && echo $W2/p1_$n/cells.npy || echo $CE) --out $W2/wm_$n.json >> $W2/log/infer_h2.log 2>&1 || stop "ZZHACT2_FAIL wm $n"; }
  say "ZZHACT2_PICKS $n"
done
say ZZHACT2_RUN_DONE
