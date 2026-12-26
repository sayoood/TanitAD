# E-GATE-K result (pod, B_POD) -- scaling A1's trained `bev_wp` gates in either direction costs PDMS: INCONCLUSIVE as sealed, k = 1 is the best of the four at the log level

Master Mind, 2026-12-03. Prereg `../../gatek/PREREG_A1_GATE_SCALE.md` (sha256 d449a8fb), reader `../../gatek/code/gatek_read.py`,
read on the pod 2026-12-03 ~20:11Z. **Tier:** T1-family NAVSIM v1.1 PDMS, non-reactive open loop; the 2,089-token navtrain
selection sample (30 logs, 7 drives); zero training (the 4 trained gate scalars multiplied by k at load; vision-only inference
untouched).

## Outcome: INCONCLUSIVE (as sealed); controls all PASS

| k | PDMS s0 / s1 | D_k = k - (k = 1), x100, s0 / s1 | log-level paired interval s0 / s1 (30 logs, B 2000) | drive level |
|---|---|---|---|---|
| 1 (registered) | 89.6729 / 89.4606 | -- | -- | -- |
| 0.5 | 86.7386 / 86.8401 | **-2.9342 / -2.6205** | [-4.792, -1.300] / [-4.218, -1.055] | CANNOT-RULE (7 drives < floor 8) |
| 2 | 88.2029 / 87.9250 | **-1.4700 / -1.5355** | [-2.596, -0.185] / [-2.899, -0.011] | CANNOT-RULE |
| 4 | 72.5002 / 71.9971 | **-17.1727 / -17.4634** | [-20.568, -13.937] / [-20.541, -14.394] | CANNOT-RULE |

F 0.2123, T = max(2F, 0.5) = 0.5. **Why INCONCLUSIVE:** the sealed outcome rule requires separation at BOTH inference seeds at
log AND drive level (the multiplicity guard, prereg sec. 4). This sample has 7 nuplan drives, below the drive bootstrap's floor of
8, so the drive level is CANNOT-RULE for every arm, and no outcome other than INCONCLUSIVE was reachable on this sample. That is a
pre-registration design defect, logged as RETRACTION_LOG R-GATEK-DRIVEFLOOR-1. The outcome is reported as written.

**What the measurement shows at the log level (a reading, not the sealed outcome):** every k != 1 is separated WORSE at both
seeds; both neighbours of the trained operating point (0.5 and 2) lose 1.5-2.9 PDMS, and k = 4 loses 17. The trained gate size is
the best of the four tested: a sharp optimum, consistent with the rest of the network being co-adapted to it. This matches
AT-OPTIMUM's pattern; the sealed rule cannot certify it on 7 drives.

## Controls (`verdict/GATEK_VERDICT.json` -> controls; all PASS)
G1 records (before / after = k x before / at end) for k 0.5, 2, 4 + G1-MUT red each; same-checkpoint gates before; G2 identity:
k = 1 through the wrapper == the plain bridge on 20 tokens (tol 0) + mutation red + k = 2 differs; G3 count guards; G4 self-pairs
0 for every arm and seed.

## Four families: each k vs k = 1 against the human log (`families/`, paired log-cluster bootstrap, 30 logs)
s0 shown (s1 in the files, same signs): k = 0.5: ADE +0.052 m, speed MAE +0.020, cross-track +0.029 m, heading +0.17 deg, tactical
lat / lon intervals include 0; k = 2: ADE +0.107, speed +0.050, cross +0.085, heading +0.39, tactical lat -1.1 pp / lon -4.6 pp;
k = 4: ADE +0.600, speed +0.287, cross +0.290, heading +1.65, tactical lat -4.8 pp / lon -13.5 pp. Distance keeping UNAVAILABLE
(no lead-agent track on the NAVSIM bridge, n 0); STRATEGIC UNAVAILABLE (no strategic output on the bridge, n 0).

## Reading and next lever (Rule Zero)
Under both the sealed outcome (INCONCLUSIVE: no gate-edit claim) and the log-level reading (AT-OPTIMUM pattern), a gate edit does
not improve A1. Stronger grounding of `bev_wp` (X3: the branch is load-bearing, +23.37 PDMS) needs TRAINING: a matched fine-tune
pair with a richer BEV / grounding lever vs a no-lever control. That is architecture/compute work and needs a PI go. The selection
lever (E-NS-HEAD H 10.09; L7-NS-1 running) is the zero-training lever in flight.

## Files
`verdict/` GATEK_VERDICT.json + read.out; `families/` 6 JSON + 6 logs + gatek_fam.out; `records/` SMOKE / G1 / G2 records and
logs, CUDA controls, roll and score logs; `seams/` the six gk seams + manifests + gatek_record.json per k; `scores/` the six score
CSVs + counts + bindings + manifests; `provenance/` pod_gatek.out, gatek_chain.out, md5 lists. NOT in git (size): the six bridge
`rows_*.jsonl` (8.4 MB each) and the scorer `*_hooks.json` / `*_rows.jsonl` / `*_calls.jsonl` (md5 in `provenance/md5_pod.txt`;
copies on the pod and in `E:/Projects/TanitAD-artifacts/mm/x2pod/gatek_out/`).
