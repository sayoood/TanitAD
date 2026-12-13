@echo off
set CUDA_VISIBLE_DEVICES=-1
set PYTHONDONTWRITEBYTECODE=1
set BS4_NR=F:/TanitAD-scratch/rollhist/deepbank/next_recov
cd /d F:\TanitAD-scratch\rollhist\deepbank\next_recov\bs4r
C:\Users\Admin\venvs\tanitad\Scripts\python.exe -I -u F:\TanitAD-scratch\rollhist\deepbank\next_recov\bs4r\run_bs4_read_mutants.py M72_bs_along_excess_not_gated M82_headfit_rows_hash_ignores_labels M83_headfit_compare_ignores_n M84_headfit_smooth_l1_beta_changed M85_driver_reads_the_whole_old_log M86_driver_blind_reads_the_whole_old_log M87_log_since_ignores_the_offset M88_engine_bs_pair_gate_truthy M89_engine_bs_pair_always_on M90_aged_headfit_claimed_computed M91_driver_headfit_step_dropped M92_driver_block_check_step_dropped  < NUL > F:\TanitAD-scratch\rollhist\deepbank\next_recov\bs4r\mutants_rest.out 2>&1
echo RC %ERRORLEVEL% > F:\TanitAD-scratch\rollhist\deepbank\next_recov\bs4r\mutants_rest.rc
