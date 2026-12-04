# HANDOFF: L7-NS-4 mask + q re-dump (dev box), queued detached 2026-12-04

State: `l7ns4_redump_locked.py run` is launched DETACHED (python pid in `C:/Users/Admin/l7ns4_work/redump_launch.pid`, log `C:/Users/Admin/l7ns4_work/redump_run.log`).
It waits for the dev-box GPU lock (`gpu_lock.acquire("l7ns4-mask-redump", 600, poll_s=15)`, never pre-empts; REFe's `l2-train` held it at launch), then dumps in chunks
(bank 10 x 500, sample s0 4 x 525, sample s1 4 x 525), merges, runs C-FAN and C-MASK, deletes its own chunk dirs. Resumable (markers).

Check:  `tail C:/Users/Admin/l7ns4_work/redump_run.log` ;  `cat C:/Users/Admin/qland/work/refcv7/devbox_gpu.lock` ; markers `C:/Users/Admin/l7ns4_work/redump/<ds>/markers/`.
Done when `C:/Users/Admin/l7ns4_work/redump/REDUMP_DONE.json` exists (per dataset: C-FAN bit-exact flag, C-MASK pass).
If the process died: re-run `C:/Users/Admin/venvs/tanitad/Scripts/python.exe E:/Projects/TanitAD-artifacts/mm/l7ns4_build/code/l7ns4_redump_locked.py run` (resumes), detached via PowerShell `Start-Process -FilePath <python> -ArgumentList -u,<script>,run -RedirectStandardOutput <log> -RedirectStandardError <err> -WindowStyle Hidden` (a Bash-tool child dies with the tool call).
Outputs (do NOT delete): `C:/Users/Admin/l7ns4_work/redump/{bank,sample_s0,sample_s1}/{fan,q}_<arm>.npz` (+ C_FAN.json, C_MASK.json). ~3.5 GB on C:.
Next step after it finishes: run `code/masked_known.py` (masked known values for card sec. 15 item 1), then the MM seals the card.

KEY FINDING (card sec. 3.1/10 premise): A1's emitted `sel_idx` is argmax of `e9_rank(sel_score_v3)` (refc_v3.py:2631-2638), not of the base `sel_score`.
The dump therefore also stores `sel_score_v3`; C-MASK is defined on it. See README.
