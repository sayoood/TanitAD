# Thor run banking on HF (MM 4a3d05, 2026-12-10)

**Why.** Every A1 / R10 run lived only on Thor (MODEL_REGISTRY Location rows: "Thor" and nothing else), and Thor's free space (19-20 GB) was below the 20 GB floor the
R10-BEV relaunch gate needs once R10-WPS's remaining snapshots land. PI ruling 2026-12-07: Thor space comes only from runs banked on HF and verified by sha256.

**What.** Private HF repo `Sayood/tanitad-nt-thor-runs` (created 2026-12-10, `private=True` read back). One folder per run, the Thor path relative to `/home/nvidia/r8ns/nt/`.

| run | files | bytes | verified | Thor deletions |
|---|---|---|---|---|
| `runs_stopped/nt-r10bev-s0` (the stopped R10-BEV run, INVALID-DOSE) | 16 | 3.99 GB | 16/16 | the 7 `.pt` (3.98 GB); small files kept |
| `runs/nt-r10scr-s0` (R10-SCR, read ADVERSE) | 26 | 6.83 GB | 26/26 | 11 mid-run snapshots (4.44 GB); kept `ckpt_ema_21837.pt`, `ckpt.pt`, `model_ema.pt`, small files |

**How each file was verified** (`bank_run.sh`, `hfbank.py`): Thor `sha256sum` -> `scp` to the dev box -> local sha256 must equal Thor's -> `upload_file` (classic LFS,
`HF_HUB_DISABLE_XET=1`) -> HF `get_paths_info(expand=True)`: an LFS file's `lfs.sha256` must equal Thor's sha256, a small file's `blob_id` must equal
`git hash-object --no-filters` of the local copy -> manifest row `VERIFIED` -> local copy deleted. One file on the dev box at a time.

**How each Thor file was deleted** (`del_r10bev_stopped.sh`, `del_r10scr_snapshots.sh`): literal absolute paths; per file, Thor's sha256 is recomputed and must equal
the HF value in the manifest before `rm`; no process may reference the run dir; each deletion logged in Thor `/home/nvidia/r8ns/nt/DELETIONS_MM_2026-12-08.log`.
Thor free space: 19 GB before, 27 GB after (`df -BG /`).

**Restore:** `huggingface_hub.hf_hub_download("Sayood/tanitad-nt-thor-runs", "<run>/<file>")`, then check the sha256 against the manifest.
Manifest columns: path in repo, bytes, Thor sha256, HF value (LFS sha256 or git blob id), verdict.
