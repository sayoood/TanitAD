. /c/Users/Admin/v1_read/env.sh
S6=C:/Users/Admin/e3read_work/pull/E3_R9_pf
M=C:/Users/Admin/w12b_tip/FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-10-26-refcv8-ship-r8-h2cn-factored/out/arms/h2cn/H2CN_DEPLOY8/DEPLOY8_POS_step48852ema_pf
export R9_W12_BATTERY_CODE=C:/Users/Admin/v1_read/tree/FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-10-15-refcv8-milestone-battery/code
cd $O
rm -f rest2.done
. /c/Users/Admin/v1_read/mg.sh
mg; $PY C:/Users/Admin/v1_read/ic_check.py $K $O $P $S6 C:/Users/Admin/v1_read/DEV_HOLD_SPLIT.json > ic2.log 2>&1; ic=$?
[ $ic = 0 ] || { echo IC-FAILED rc=$ic > rest2.done; exit 1; }
mg; $PY $K/r9_pr_v1.py score --cells $O/cells --fit-info $O/fit/V1_FIT_INFO.json --split C:/Users/Admin/v1_read/DEV_HOLD_SPLIT.json --e3-s6-dump-s0 $S6/s6_s0 --e3-s6-dump-s1 $S6/s6_s1 --compliant-npz-s0 ${M}_s0.npz --compliant-npz-s1 ${M}_s1.npz --v0-go-w1 PASS --v0-go-w5 PASS --out $O/V1_EVIDENCE.json > score.log 2>&1 || { echo SCORE-FAILED > rest2.done; exit 1; }
mg; $PY $K/r9_pr_v1_rule.py --evidence $O/V1_EVIDENCE.json --out-dir $O > rule.log 2>&1; echo RULE-rc=$? > rest2.done
