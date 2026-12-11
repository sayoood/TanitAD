# R10-WPS seal (PREREG_R10WPS sec. 8 S2.2 + S5) - build done, CPU only
Files (export tree C:/Users/Admin/r10wps_seal/stack, base 9e29e157): scripts/launch_gate.py (CRLF), tests/test_r10_wps_gate.py (CRLF), ops/runs.d/nt-r10wps-s0.argv.json (CRLF), NEW tests/test_r10wps_gradshare_identity.py (CRLF).
- launch_gate.py: `_R10W_PREREG_BLOB`=457f2070... (R10W-PREREG closed), `R10W_GS_TERMS`/`R10W_GS_AT` required values in `_r10wps_profile` only. R10W-CALIBRATION stays OPEN.
- argv: --grad-share-terms tac_v6,map_hires,r10_wps ; --grad-share-at 13750,16250,18700,21250,23750,24950 (nothing else).
- Trainer accepts rows: grad_share.parse_at (tanitad/train/grad_share.py:88-116: multiple of --grad-share-every 50, <= --steps 24956), parse_keep :72 (r10_wps in TERMS :53), trainer gates scripts/refc_v3_train.py:960-975 (pre-flight) and :11933-11937, due at :12145. No row refused. No "after warm restart" check exists in code.
- Bit-identity: IDENTICAL on both paths (measure, fp32_replay): params, buffers, optimizer state, torch/python/numpy RNG. Mutations (param nudge; RNG draw) go RED. bf16-lever toggling in fp32_replay NOT exercised on CPU (UNVERIFIED).
- Tests before 1155 passed 3 skipped; after 1162 passed 3 skipped (+6 identity, +1 S22 gate test); 0 failures.
Next: MM lands the four files (CRLF preserved); calibration -> _R10W_DOSE_CAL + argv w_cal.
