# V1 runbook (rung V1 of the SEALED PREREG_R9_PROGRESS_RESIDUAL)

Kit files (repo-relative): `stack/ops/r9e3_read/{r9_pr_v1.py, r9_pr_v1_rule.py, r9_pr_v1_train_inputs.py, r9_pr_v1_thor.sh}`, tests `stack/tests/test_r9_pr_v1*.py`.
Evidence classes: MEASURED = probed 2026-12-05 over read-only ssh (Thor was training); ESTIMATED = derived; UNVERIFIED = never run.

## 0. Where the data is (MEASURED) -- nothing is downloaded or uploaded
* The 37 GB train300 subset is NOT a copy: `/home/nvidia/data/refcv8-b1-416x1024-train-4572/` holds 4572 `<clip>.v2ep.pt` SYMLINKS into `/home/nvidia/data/physicalai-b1-w120-416x1024cyl/` (the 366 GB frame store, already on Thor). `inputs` selects 300 of the 4572 by sha256(id).
* Eval139: `/home/nvidia/data/refcv6-b1-416x1024-eval139` (141 entries), E3's read windows `$R9E3_OUT/E3_R9_pf/windows_s{0,1}.json`, E3 raw dumps `$R9E3_OUT/E3_R9_pf/dump_s{0,1}` (with `decisions/`), `R9E3_OUT=/home/nvidia/r8ns/r9e3/runs/E3_READ`.
* E3-final: `/home/nvidia/r8ns/r9e3/runs/r9e3-K2DC02/model_ema.pt` (404 MB) + `config.json`; `summary.json` done true, final_step 73280.
* Train inputs the roll needs: labels `/home/nvidia/data/v8labels/labels/s2_labels_v8_train.jsonl.gz`, speed sidecar `/home/nvidia/data/refcv6_speed_max_v8_train.jsonl`, v9 `/home/nvidia/refcv8_v9labels/release_train4572/v9_labels_train.npz` (md5 83e30bd3791f0767707eade5f4671759 = E3's `--r8-v9-md5`).
* Read tree (frozen): `/home/nvidia/r8ns/r9e3/read_tree_10f780de90ba_e3` (commit 10f780de90ba...). Python `/home/nvidia/venvs/tanitad-train/bin/python`. GPU lock `/home/nvidia/refcv7_post/thor_gpu.lock`. Thor root had 30 GB free (97 %).

## 1. Cost (ESTIMATED from a MEASURED rate)
* MEASURED: E3's camera-blind eval roll, os-only, 4,754 windows / 139 clips: 1,536 s, peak CUDA 1.246 GiB (`E3_R9_camblind/blind_roll_s0.json`).
* eval139 identity roll (seed 0): ~26 min. train300 (~10k windows at stride 5, ESTIMATED): ~55 min. Total ~1.4-1.5 Thor-h (+ model loads), far below the prereg's 5-6 h guess. Second eval seed (V1_ZCHECK=1, the L-5 check): +26 min.
* Output ~ a few GB at most (os-only dumps + banks). The CPU fits are dev-box work: ESTIMATED 2-3 CPU-h (18 `h2n_fit` calls on ~7-10k rows; ESTIMATED), < 1 GB RAM each.

## 2. Memory / start gate
Thor shares one unified memory pool with training. `preflight` REFUSES (rc 6) unless: no trainer / supervisor process, no GPU compute app, free disk >= 12 GB, MemAvailable >= 30 GB. E3 is the process holding Thor; launch only when the refcv10 S2 arms have released it.
Dev box (CPU jobs): wait until commit headroom (CommitLimit - CommitTotal) >= 6 GB (the box was at 1.5-3 GB on 2026-12-05).

## 3. Thor commands
```
R=/home/nvidia/r8ns/r9e3; mkdir -p $R/v1_kit            # copy the 3 kit py files + r9_pr_v1_thor.sh there (scp; no writes elsewhere)
source $R/read_tree_10f780de90ba_e3/stack/ops/r9e3_read/r9e3_read_env.thor.sh 10f780de90ba
export V1_KIT=$R/v1_kit V1_OUT=$R/runs/E3_READ/V1
bash $V1_KIT/r9_pr_v1_thor.sh preflight                   # read-only
bash $V1_KIT/r9_pr_v1_thor.sh smoke  --dry                # prints every command
nohup setsid bash $V1_KIT/r9_pr_v1_thor.sh all < /dev/null > $V1_OUT.log 2>&1 &     # preflight, inputs, smoke (12 windows), roll; ONE lock hold per phase
```
Progress: `grep ZZV1 $V1_OUT/V1_STATUS.txt`. A phase is skipped when its artifacts exist. `roll` refuses without `SMOKE-OK`.
Outputs: `$V1_OUT/eval139/{ztac_eval.npz,dump_s0,roll_s0.json}`, `$V1_OUT/train300/{ztac_train.npz,dump,roll.json}`, `$V1_OUT/train300_sha12.json` (landable), `$V1_OUT/private/` (RAW ids and windows: never land).
UNVERIFIED (first thing the smoke must show): that `camblind_roll_r9.py --camera identity` honours the train remap placed at its hard-coded relative EVAL_REMAP path, and that `--smoke-stop-after` leaves a bank. If the smoke fails, the fallback is a train-roll driver in the style of refcv8's `roll_seed_r8_train.py` (battery code dir): report, do not improvise.

## 4. Dev-box steps after the rolls (CPU, each < 1 GB)
Pull `eval139/` and `train300/` plus E3's `E3_R9_pf/dump_s{0,1}` (S2) and the S6 dumps (local copies exist at `C:/Users/Admin/e3read_work/pull/E3_R9_pf/s6_s{0,1}`; the Thor S6 dir is the read's), and the floor dump. PY=`C:/Users/Admin/venvs/tanitad/Scripts/python.exe -I -X utf8`, CUDA hidden, `memgate` first.
```
$PY r9_pr_v1.py rows --target 8knot --rows train300 --train-dump T/train300/dump --train-bank T/train300/ztac_train.npz --eval-bank T/eval139/ztac_eval.npz \
     --eval-dump-s0 E3_R9_pf/dump_s0 --eval-dump-s1 E3_R9_pf/dump_s1 --train-sha12 train300_sha12.json --out v1_rows.npz
$PY r9_pr_v1.py fit --rows v1_rows.npz --out-dir fit                  # TS-D TS-S K-DER CF-D + the O2 table (the long step)
$PY r9_pr_v1.py apply --rows v1_rows.npz --fit fit/v1_fit.npz --out-root cells --s2-dump-s0 ... --s6-dump-s0 ... (and s1)
IC (before trusting score): apply with the identity shift (arc(plan8) - arc(P8)) must reproduce E3's dump `os` (the unit test does this on synthetic data); then score arm E3-raw vs itself.
$PY r9_pr_v1.py score --cells cells --fit-info fit/V1_FIT_INFO.json --split DEV_HOLD_SPLIT.json --e3-s6-dump-s0 ... --e3-s6-dump-s1 ... --v0-go-w1 PASS --v0-go-w5 PASS --out V1_EVIDENCE.json
$PY r9_pr_v1_rule.py --evidence V1_EVIDENCE.json --out-dir .       # V1-G / V1-M / V1-N (rc 0) or UNDEFINED / INCOMPLETE / INVALID (rc 1)
```
`score` (the glue to the sealed readers) is the part NOT exercised on real data here (the readers need the full 139-episode dumps): run it first on cells built from the identity shift.

## 5. Not done / needs the MM
Landing (nothing is staged or committed). The `tip` has no `r9_pr_v1*` entries in any launch gate. No bar, seal or prereg line was touched.
