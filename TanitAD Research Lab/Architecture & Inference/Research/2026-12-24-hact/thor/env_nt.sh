# source me after nothing: env.sh plus the navtest places of H-HACT-NAVTEST-1. NT_SET=real (navtest) or rehearsal (R1 through the same code)
. /home/nvidia/hact/env.sh
NTB=/home/nvidia/r8ns/navtest; REH=${NT_REHEARSAL:-0}
if [ $REH = 1 ]; then
  WN=$H/work_ntr; SITE_IN=$NTR/inputs/navtrain_sample_inputs.json.gz; SITE_BANK=$NTR/frame_bank; SITE_LOGS=$NTR/navsim_logs/trainval; SITE_MC=$MCS
else
  WN=$H/work_nt; SITE_IN=$NTB/inputs/navtest_inputs.json.gz; SITE_BANK=$NTB/frame_bank; SITE_LOGS=$NTB/nsdata/openscene/navsim_logs/test; SITE_MC=$NTB/nsexp/w3_navtest_v1/metric_cache_navtest
fi
TREE=$H/tree_35faff5189f7; [ -s $H/TREE_NT ] && TREE=$(cat $H/TREE_NT)
[ -s $H/GO_HACT_NAVTEST_20261225.txt ] || { echo ZZHACT_NT_NO_GO; exit 2; }
mkdir -p $WN/log $WN/infer $WN/fan_sh
say() { echo "$(date -u +%FT%TZ) $*"; }
stop() { say "$1"; exit ${2:-1}; }
