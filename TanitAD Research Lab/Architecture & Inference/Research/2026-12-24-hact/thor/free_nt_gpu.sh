#!/bin/bash
# free_nt_gpu.sh: the one graphics-card step of card H-HACT2-20 (PREREG_HACT2U.md): the navtest pictures as the encoder of the adopted run Tf0 gives them, about 14 minutes, no training. After the joint run Jf0, under the machine's lock,
# with the code Tf0 was read with on 2026-12-26. p/free_nt.sh Tf0 (processor only) waits for its result and does the rest. Own pause file, so that the queue's one (YIELD) does not stop it. JO, TLOCK, CMD, NAP are for the rehearsal only.
. /home/nvidia/hact/env_nt.sh; A=Tf0; S=$H/tree_1b5ed2857ee7/stack/scripts; O=$WN/p2_$A; JO=${JO:-$H/chain_joint.out}; LOCKF=${TLOCK:-$LOCKF}; NAP=${NAP:-30}; LOG=${LOG:-$WN/log/feats3_$A.log}
[ -s $H/GO_FREENT_20261228.txt ] || stop ZZFREENTGPU_NO_GO 2; [ -s $H/runs2/$A/final.pt ] && [ -d $S ] || stop "ZZFREENTGPU_FAIL the run or its code is not there"
CMD=${CMD:-"$PY $S/hact2_data.py feats --out $O --site $WN/site.json --work $WN --eyes $H/runs2/$A/final.pt --weights /home/nvidia/tanit-astra-research/models/dinov3_l --tap $(cat $H/TAP_H2) --yield-file $H/YIELD_FREENT"}
free() { df --output=avail -BG /home | tail -n 1 | tr -dc 0-9; }; say "ZZFREENTGPU_ARMED waits for the end of the joint run"
until grep -qE "ZZJOINT_TRAINED|ZZJOINT_FAIL|ZZJOINTREAD" $JO; do sleep $NAP; done
for k in $(seq 1 60); do w=0; until [ "$(free)" -ge 13 ]; do [ $w = 0 ] && say "ZZFREENTGPU_WAIT disk $(free) GB"; w=1; sleep $NAP; done
  until flock -w 3600 "$LOCKF" true; do :; done
  ( gpu_take; say "ZZFREENTGPU_START with the lock, free $(free) GB"; $CMD > $LOG 2>&1 9>&-; grep -q ZZH2_FEATS_DONE $LOG ) > ${LOG%.log}.try 2>&1; r=$?; cat ${LOG%.log}.try
  [ $r = 0 ] && { say "ZZFREENTGPU_DONE $(tail -n 1 $LOG)"; exit 0; }
  grep -qE "ZZHACT_GPU_BUSY|ZZHACT_LOCK_TIMEOUT|ZZHACT_NO_TOKEN" ${LOG%.log}.try || stop "ZZFREENTGPU_FAIL $(tail -n 2 $LOG | cut -c1-300)"; sleep $NAP; done; stop "ZZFREENTGPU_FAIL the card never came free"
