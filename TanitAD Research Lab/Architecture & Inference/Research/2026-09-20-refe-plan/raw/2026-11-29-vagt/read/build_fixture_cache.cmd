@echo off
rem Re-creates the 16-token HC40 metric-cache fixture that tests/test_navsim.py::test_hc40_calibration_smoke_on_16_cached_tokens needs (own temp; ~46 s; NAVSIM venv, CPU).
set PYTHONPATH=F:/Archive/devbox-C/navsim/navsim-3e8291bfa89ff247231e0227778840cd0a036896
set CUDA_VISIBLE_DEVICES=-1
C:\Users\Admin\navsim-crun\venv\Scripts\python.exe E:\Projects\TanitAD-artifacts\vdactrk\build\b2b\mc_build_hc40.py --meta-dir F:/vdactrk_trk_hc40/navsim_logs/trainval --pairs E:/Projects/TanitAD-artifacts/vagt/read/fixtures/hc40_pairs.json --cache-root E:/Projects/TanitAD-artifacts/vagt/read/fixtures/mc_hc40
