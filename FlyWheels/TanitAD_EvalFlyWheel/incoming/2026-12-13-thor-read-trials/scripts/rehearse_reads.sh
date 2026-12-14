K=F:/TanitAD-scratch/readkit; I=FlyWheels/TanitAD_EvalFlyWheel/incoming
export READKIT=$K INP=E:/Projects/TanitAD-artifacts/mm/x2pod/navtest/workspace/r8ns/navtest/inputs/navtest_inputs.json.gz A1XC_SELECTION=$K/$I/2026-12-06-a1xc-read/results/read/SELECTION_A1XC.json W=F:/TanitAD-scratch/bevtrial/work SSH_BIN="bash /f/TanitAD-scratch/bevtrial/fakessh.sh" GLIVE_GATE_DIR=gate_3201be5ce256_nt-r10bev-s0 GLIVE_SMOKE_TS=20261213T000252 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=3
P="bash /f/TanitAD-scratch/readkit/$I/2026-12-13-thor-navtest-read/dev/thor_pull_read.sh"
for x in ${*:-"a1xc:pull a1xc:backend r10bev:f_inf r10bev:pull r10bev:families r10bev:read"}; do for y in $x; do echo "--- $y"; $P ${y%%:*} ${y##*:} 2>&1 | tail -n 3 | cut -c1-900; done; done
