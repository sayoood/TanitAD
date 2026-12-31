@echo off
rem VAGT gate sweep: every deliberate-regression arm of vagt_gate.py on the tiny fixture (CPU only). Detached; ends by writing logs\FRZ_SWEEP_DONE.
rem Run via WMI (CreateFlags 0x08000200, stdin NUL).  The fixture scratch (vagt\tmp\gfx) is rebuilt by each section; delete it after DONE.
set CUDA_VISIBLE_DEVICES=-1
set PYTHONIOENCODING=utf-8
set PY=C:\Users\Admin\venvs\tanitad\Scripts\python.exe
set V=E:\Projects\TanitAD-artifacts\vagt
cd /d %V%\build\tests
for %%S in (base hyg dvb live eval ckpt suite refusals trainer derange arms) do (
  %PY% test_vagt_gate.py --only %%S --scratch %V%\tmp\frzgfx_%%S > %V%\logs\frz_gate_%%S.log 2>&1
  echo %%S rc=%errorlevel% >> %V%\logs\FRZ_SWEEP_STATE.txt
)
%PY% -m pytest -q -p no:cacheprovider test_agent_head.py > %V%\logs\frz_pytest_agent_head.log 2>&1
echo pytest_agent_head rc=%errorlevel% >> %V%\logs\FRZ_SWEEP_STATE.txt
%PY% -m pytest -q -p no:cacheprovider test_vagt_checker_geo.py > %V%\logs\frz_pytest_checker_geo.log 2>&1
echo pytest_checker_geo rc=%errorlevel% >> %V%\logs\FRZ_SWEEP_STATE.txt
rem B3 (MF-T) tests run in the NAVSIM venv, read-only on F:/ and ttcveto/
set PYTHONPATH=F:/Archive/devbox-C/navsim/navsim-3e8291bfa89ff247231e0227778840cd0a036896;C:/Users/Admin/navsim-crun/nuplan-devkit
set OMP_NUM_THREADS=1
C:\Users\Admin\navsim-crun\venv\Scripts\python.exe -m pytest -q -s -p no:cacheprovider -W ignore test_vagt_checker_mft.py > %V%\logs\frz_pytest_checker_mft.log 2>&1
echo pytest_checker_mft rc=%errorlevel% >> %V%\logs\FRZ_SWEEP_STATE.txt
echo done > %V%\logs\FRZ_SWEEP_DONE
