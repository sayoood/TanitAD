# HANDOFF capscorecard (2026-12-05)
Done: frame check, scorecard, 16 tests, CAP-0 on full navtest (12,146 tokens, 136 logs, 0 label errors) + sample tier. Nothing committed or pushed (MM lands).

## Land (repo base `FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-12-04-capscorecard/`, longest path ~85 chars)
code/*.py, code/*.sh (famext.py is the patched copy; compare with the mirror's, one hunk) | tests/test_cap_scorecard.py + tests/_ref/** | CAP0_RESULT.json, CAP0_REPORT.md, AMENDMENTS_PROPOSED.md, README.md, HANDOFF.md | logs/* | fixtures/*.gz (labels, fan terms, ADE: re-run `run_cap0.py` without the pod).
Rerun on the dev box: `bash code/finish_cap0.sh` needs the pod; otherwise gunzip fixtures and call run_cap0.py (--x2-verdict X2_VERDICT.json, --human HUMAN_navtest.csv from 2026-09-19-navsim-v1-navtest, A1 CSVs from the pod).
MM decisions: A1..A8 in AMENDMENTS (yellow light, navtest fan roll, jerk, red-slice timing A6, LEAVE_ACC). Next for S2 arms: run cap_label on the arm's seams and add the guard vs A1X-C (paired cells exist: `delta_cell`).

## Deletions (PI rule 2026-11-07), by literal path, DONE
* Pod: /workspace/capsc/old_v1 (11 MB, superseded partial labels), probe1-10.py, prof.sh, lab_count.py (~0.1 MB). KEPT until the MM has landed the package: /workspace/capsc/out (48 MB, the label shards / fan terms / frame check, also banked gzipped in fixtures/) and /workspace/capsc/code + run scripts; delete them after landing (literal path /workspace/capsc).
* Dev box: C:/Users/Admin/capsc_work/src (45 MB: pulled CSVs, label shards, X2_VERDICT.json, HUMAN_navtest.csv, probes, dry-run output; sources remain on the pod and in the mirror). Kept: C:/Users/Admin/capsc_work/package (7.7 MB). Nothing written to E:. Nothing deleted in the session scratchpad.
