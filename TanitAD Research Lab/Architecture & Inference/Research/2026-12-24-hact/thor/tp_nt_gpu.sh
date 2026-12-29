#!/bin/bash
# tp_nt_gpu.sh: the one graphics-card step of card H-HACT2-27 (PREREG_HACT2AB.md): the navtest pictures as the encoder of the run Tp0 gives them, about 14 minutes, no training. Under the machine's lock, with the code Tp0 was trained and read with.
# p/tp_nt.sh Tp0 (processor only) waits for its result and does the rest. Needs GO_TPNT_20261229.txt with the PI's own words. TLOCK, CMD, NAP, LOG, GOF are for the rehearsal only.
. /home/nvidia/hact/env_nt.sh; A=Tp0; S=$H/tree_8f1e751356fe/stack/scripts; O=$WN/p2_$A; LOCKF=${TLOCK:-$LOCKF}; NAP=${NAP:-30}; LOG=${LOG:-$WN/log/feats3_$A.log}
[ -s ${GOF:-$H/GO_TPNT_20261229.txt} ] || stop ZZTPNTGPU_NO_GO 2; [ -s $H/runs2/$A/final.pt ] && [ -d $S ] || stop "ZZTPNTGPU_FAIL the run or its code is not there"; (cd $H/p && sha256sum -c --quiet PREREG_HACT2AB.md.sha256) || stop "ZZTPNTGPU_FAIL card"
CMD=${CMD:-"$PY $S/hact2_data.py feats --out $O --site $WN/site.json --work $WN --eyes $H/runs2/$A/final.pt --weights /home/nvidia/tanit-astra-research/models/dinov3_l --tap $(cat $H/TAP_H2) --yield-file $H/YIELD_TPNT"}
free() { df --output=avail -BG /home | tail -n 1 | tr -dc 0-9; }; say "ZZTPNTGPU_ARMED"
for k in $(seq 1 60); do w=0; until [ "$(free)" -ge ${GB:-18} ]; do [ $w = 0 ] && say "ZZTPNTGPU_WAIT disk $(free) GB"; w=1; sleep $NAP; done
  until flock -w 3600 "$LOCKF" true; do :; done
  ( gpu_take; say "ZZTPNTGPU_START with the lock, free $(free) GB"; $CMD > $LOG 2>&1 9>&-; grep -q ZZH2_FEATS_DONE $LOG ) > ${LOG%.log}.try 2>&1; r=$?; cat ${LOG%.log}.try
  [ $r = 0 ] && { say "ZZTPNTGPU_DONE $(tail -n 1 $LOG)"; exit 0; }
  grep -qE "ZZHACT_GPU_BUSY|ZZHACT_LOCK_TIMEOUT|ZZHACT_NO_TOKEN" ${LOG%.log}.try || stop "ZZTPNTGPU_FAIL $(tail -n 2 $LOG | cut -c1-300)"; sleep $NAP; done; stop "ZZTPNTGPU_FAIL the card never came free"
