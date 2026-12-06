# RUNBOOK: A1X-C read on B_POD (every command, every done-marker)

Pod = RunPod A5000 (`bash C:/Users/Admin/ep23_work/pod.sh '<cmd>'` for the dev-box side; the address file is never printed). Pod kit dir: `/workspace/r8ns/x2x3kit/a1xc/`. Outputs: `/workspace/r8ns/nt/x4c/` (new; A1's `x2x3/` is read-only to this kit). **Assert on markers/artifacts, never on an rc.**
Order and decisions: `A1XC_READ_PLAN.md` section 5 first.

## 0. Ship (MM; small files only, no data from home)
1. Dev box: export the read kit once: `git -c core.autocrlf=false archive <tip> stack taniteval FlyWheels/.../2026-10-19-refcv8-navsim/code/navsim_bars8.py FlyWheels/.../2026-10-21-refcv8-wiseft/families/code/paired_families_navsim.py` into `$READKIT`; for the families tool rewrite its hard-coded root exactly as A1's `x2_pull_read.sh` does (`sed "s#^D = \"D:/Projects/TanitAD\"#D = \"$READKIT\"#"` -> `paired_families_navsim.readkit.py`).
2. Pod: copy `pod/*.sh` of this kit into `/workspace/r8ns/x2x3kit/a1xc/` (LF endings). Rebuild check on the dev box: `python code/build_kit_scripts.py --a1-dir <2026-12-02-nt-a1-navtest-read> --out pod --check` must print nothing.
3. Read-only path probe (must end `missing=0`): `B=$(base64 -w0 code/a1xc_paths_check.sh); bash pod.sh "echo $B | base64 -d | WHERE=pod bash"` and the same with `ssh -n tanitad-thor` / `WHERE=thor`. (2026-12-06 result: pod 0 missing, Thor 0 missing, dev 0 missing.)
4. `AMENDMENT_ACK_A1XC.txt` into `/workspace/r8ns/nt/`: **MM writes it** (go text and date, blob shas of P / A2 / A3 / `AMENDMENT_ACK_NT.txt`, the R2 ruling). Not needed for steps 1-4.

## 1. Copy the checkpoints (Thor-side process, no GPU; `thor/README_THOR.md`)
Append `thor/a1xc_items.tsv` to `/home/nvidia/r8ns/podxfer/items.tsv`, then `xfer_stream.sh XCE` (4 EMA + metrics/config/summary/zerograd, ~26 min) . Done = `run2/XCE.DONE`. Then `bash dev/mk_a1xc_md5.sh` (prints and refuses on any Thor/pod md5 mismatch), then `--write`. Marker `ZZA1XCMD5_WRITTEN`. `xfer_stream.sh XCR` (RAW) later.
EMA-first: `KINDS=ema bash dev/mk_a1xc_md5.sh --write`, and launch the pod step with `KINDS=ema` in its environment (gates and rolls EMA only; ends ZZSEL_ema_DONE then ZZSEL_ALL_DONE). After the RAW copy rerun both with the default `KINDS="ema raw"`.

## 2. Selection rolls and scoring (pod GPU + CPU)
`bash $K/pod_a1xc_sel.sh --dry` first (prints gates; must show no `ZZREFUSE`). Then
`cd /workspace/r8ns/nt/x4c; nohup setsid bash /workspace/r8ns/x2x3kit/a1xc/pod_a1xc_sel.sh > pod_a1xc_sel.out 2>&1 < /dev/null &`
Markers: `ZZWROLLED_ema<step>_R8_LEGAL{,_s1}`, `ZZSCORED_r8sel_ema<step>_...`, **`ZZSEL_ema_DONE`** (EMA done, ~2.8 h), `ZZSEL_raw_DONE`, `ZZSEL_ALL_DONE`.
Assert: each `.../sample/scores/r8sel_ema<step>_<arm>/*.counts.json` has `"status": "PASS"`.

## 3. Selection (dev box, seconds)
`W=E:/Projects/TanitAD-artifacts/mm/a1xc READKIT=<export> bash dev/a1xc_pull_read.sh pull_sample` then `... select`. Read `SELECTION_A1XC.json`: `chosen_step`, `navtest_read`, `F_inf`, `plateau_holds`, `controls` (`INCUMBENT_reads_89.5667` must pass; the file says `status OK`).
* `navtest_read: false` -> **STOP: outcome NO-SAMPLE-GAIN** (A2:37-38), report all numbers, no navtest read, no controls needed.
* else continue with `<chosen>`.

## 4. Controls on the chosen snapshot (pod; GPU ~0.3 h)
`bash pod_a1xc_ctrl.sh --dry <chosen>` then
`cd /workspace/r8ns/nt/x4c; nohup setsid bash /workspace/r8ns/x2x3kit/pod_gpu_stage.sh pod_a1xc_ctrl bash /workspace/r8ns/x2x3kit/a1xc/pod_a1xc_ctrl.sh <chosen> > pod_a1xc_ctrl.out 2>&1 < /dev/null &`
Done = **`ZZCTRL_ALL_PASS`** (K7 + its mutation arm RED, K6, K5 clause 1 BLIND < STOP 67.5714, clause 2 wrong-token turn cell lower, K5 self-test RED). Any `ZZCTRL_FAIL_*` / `ZZREFUSE_*` = **no verdict** (P:101). Optional beside, non-gating: `bash $K/a1xc_roll_sample.sh xcinc /workspace/r8ns/nt/runs/nt-a1-s0/ckpt_ema_12478.pt R8_LEGAL` under the GPU lock (plan section 5, item 2).

## 5. The ONE navtest read (pod GPU 1.5 h + CPU 0.6 h)
Needs `ZZCTRL_ALL_PASS`, `AMENDMENT_ACK_A1XC.txt`, `a1xc_md5.txt`. `bash pod_a1xc_nt.sh --dry <chosen>` must end `would_refuse=0`, then
`cd /workspace/r8ns/nt/x4c; nohup setsid bash /workspace/r8ns/x2x3kit/pod_gpu_stage.sh pod_a1xc_nt bash /workspace/r8ns/x2x3kit/a1xc/pod_a1xc_nt.sh <chosen> > pod_a1xc_nt.out 2>&1 < /dev/null &`
Markers: `ZZROLLED_xc_SMOKE20`, `ZZROLLED_xc_FULL`, `ZZSCORED_r8nt_xc_R8_LEGAL`, `..._s1`, **`ZZNT_ALL_DONE`**. Assert on `navtest/xc/scores_navtest/r8nt_xc_<arm>/*.counts.json` `"status": "PASS"` and `"rows_jsonl_tokens": 12146`. **No second read** (A2:44).

## 6. Read (dev box)
`R2=<apply|raw from the MM> ... bash dev/a1xc_pull_read.sh pull_nt`, `... read`, `... families`. Outputs `$W/A1XC/A1XC_VERDICT.json` (done = `status OK`) and `$W/A1XC/families/*.json` (P1/P2/P3 pass in each). Register rows to update in the same turn: `GOALS_AND_CLAIMS.md` (A1X-C outcome, S1a reading), `MODEL_REGISTRY.md` (cite the raw JSON).

## 7. RAW (reported beside, never chosen; after step 5)
`xfer_stream.sh XCR`, then `pod_a1xc_sel.sh` (its RAW half), `pull_sample` again; `select` re-reads RAW into `raw_reported_beside_never_chosen`. Never re-run `select` to change `chosen_step`.

## 8. Cleanup (standing delete rule; by literal path, log path + size, only after the numbers are banked and verified)
Pod: `/workspace/r8ns/nt/x4c/sample/*/bridge/rows_*.jsonl`, `.../navtest/xc/bridge_navtest/rows_*.jsonl` after the dev-box pull is md5-verified. Keep the A1X-C checkpoints on the pod until the S2 read decision. Dev box: `$W/sample`, `$W/navtest` pulled copies once banked.

## Dry run done in this build (dev box CPU)
`python code/dry_run.py --a1-results <A1 results> --navtest-inputs <navtest_inputs.json.gz> --a1read-code ... --bars8-path ... --ci-path ... --out-dir results/dry_run --scratch <fresh dir>` (`PYTHONPATH` = the taniteval export; `CUDA_VISIBLE_DEVICES=-1`). Result `results/dry_run/DRY_RUN_REPORT.json`: `ALL_OK true`. Stand-in data, **not a result**.
