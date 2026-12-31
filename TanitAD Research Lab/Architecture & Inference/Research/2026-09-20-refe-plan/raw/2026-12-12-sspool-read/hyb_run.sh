#!/bin/bash
# MM DIAGNOSTIC (2026-12-11): hybrid OOF sets for SS_S0RED s0, scored by the chain's own l2_cv.py. CPU only, nice 10, scratch dir /workspace/refe/mmpeek.
export CUDA_VISIBLE_DEVICES=-1
R=/workspace/refe; CODE=$R/ssp/pkg_ssp/refe; PK=/workspace/refe/mmpeek; PYV=$R/venv/bin/python
nice -n 10 $PYV -I $PK/hyb_build.py $R/run_ssp/oof_ss_s0red $PK s0 || { echo ZZHYB_FAIL build; exit 1; }
for N in keepC1_ep keepC1_ttc keepC1_nc_dac keepC1_all_but_ep; do
  nice -n 10 $PYV $CODE/l2_cv.py --index $R/ssp/index_judge_pod.csv --oof-dir $PK/hyb_s0_$N --arm s0 --out $PK/cv_hyb_s0_$N.json
  echo "ZZHYB $N rc $?"
done
nice -n 10 $PYV -I $PK/peek_tab2.py $PK/cv_select_ss_s0red_s0.json $PK/cv_hyb_s0_keepC1_ep.json $PK/cv_hyb_s0_keepC1_ttc.json $PK/cv_hyb_s0_keepC1_nc_dac.json $PK/cv_hyb_s0_keepC1_all_but_ep.json
echo ZZHYB_END
