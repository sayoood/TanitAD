# HANDOFF P9-EXIT-VLM (2026-12-06): BLOCKED ON A WEIGHTS DOWNLOAD GO. Code, event table, frames, tests, DRAFT prereg are done. No VLM has run. Not sealed.

## Why it stopped (named blockers)
1. NO VLM WEIGHTS ARE CACHED. ~/.cache/huggingface/hub holds config.json only for Cosmos-Reason2-8B, Cosmos-Reason1-7B, Qwen3-VL-8B (+unsloth bnb), Qwen2.5-VL-3B (empty); no .safetensors anywhere probed (hub, E:/Projects/TanitAD-artifacts, E:/TanitAD-scratch, tanitad-data).
   A download needs the PI's explicit go (the brief allowed it, but a brief from an agent is not the PI's yes). Not downloaded.
2. THE DEV-BOX GPU IS AN RTX 4060, 8,188 MiB (not an L40), ~1.5 GB already used by the desktop. Cosmos-Reason2-8B / Qwen3-VL-8B bf16 (17.5 GB) cannot run. Options (sizes from the HF API, MEASURED 2026-12-06):
   a. unsloth/Qwen3-VL-4B-Instruct-bnb-4bit, 3.48 GB, apache-2.0, plus `pip install bitsandbytes` into venvs/tanitad (~100 MB; not installed: bnb missing). RECOMMENDED for the 8 GB card.
   b. unsloth/Qwen3-VL-8B-Instruct-bnb-4bit, 7.23 GB: too big for 8 GB with 1.5 GB in use (WDDM spill likely).
   c. a pod GPU (the brief said dev box only; PI call): then Cosmos-Reason2-8B (the programme's usual VLM) fits.
3. GPU LOCK held: C:/Users/Admin/qland/work/refcv7/devbox_gpu.lock = {"job":"t8_T8_s0","pid":8100,"acquired":"2026-12-06T09:14:53"}. Not mine; do not touch. `p9vlm_run.py --lock-wait` polls until free and VRAM < 3,500 MiB.

## Done (MEASURED)
* Event table: 2,112 events (train4572 1,817 on 1,416 clips; outside 295 on 239 clips); ref POS 45 (44 clips) / NEG 1,727 / UNLABELED 45; 0 events without a local mp4. Local only (clip ids): C:/Users/Admin/p9vlm_work/out/events_vlm_LOCAL_ONLY.npz.
* Frame extraction (CPU, 4 frames x 512x288 JPEG): 20-event dry decode 8.6 s wall (4 workers), 0.43 s/clip -> full ~12 min. FULL extraction was started detached (log out/frames_all.log; 8,448 files expected, 4,272 at hand-off time; resumable: rerun
  `python p9vlm_frames.py out/events_vlm_LOCAL_ONLY.npz frames --all --workers 5`). Frames dir C:/Users/Admin/p9vlm_work/frames (~0.2 GB, temp).
* Dry-run ids (<= 20, seed 20261207): 16,116,300,559,572,721,741,827,867,882,970,1073,1149,1206,1330,1791,1833,1920,1968,2058 (frames already extracted).
* Tests: stack/tests/test_p9_exit_vlm.py, 10 passed (CPU). p9vlm_run.py is UNTESTED on GPU (transformers 5.15 AutoModelForImageTextToText + letter-logit read; chat-template call may need a fix on first run).
* DRAFT prereg PREREG_P9_EXIT_VLM_DRAFT.md (bars V0-V5, both outcomes, next arms). NOT sealed: two FILL fields (model, final prompt md5).

## Exact next steps
1. PI go for the download (option a/b/c). venv python: C:/Users/Admin/venvs/tanitad/Scripts/python.exe (never bare python3).
2. Dry run: `python p9vlm_run.py out/events_vlm_LOCAL_ONLY.npz frames out/dry --model <path> --arm main --ids <the 20 ids> --lock-wait`; read s/pass, letter mass (median >= 0.5), WDDM spill (Get-Counter GPU Process Memory). Set PYTORCH_CUDA_ALLOC_CONF=garbage_collection_threshold:0.6,max_split_size_mb:512 and CUDA_VISIBLE_DEVICES=0 explicitly. Read NO bar.
3. Fill the FILL fields, rename the draft to PREREG_P9_EXIT_VLM.md, `python -c "import p9vlm_lib as L;print(L.seal_file(<path>))"`, then launch the full arm (4,224 passes) + `--arm shuffle` (600 passes) + `--arm noq`, DETACHED (WMI CreateFlags 0x08000200, `< NUL`), STATUS at out/STATUS_<arm>.json.
4. Fresh agent reads results against V0-V5 into P9_VLM_RESULT.md (not written), writes the 40 control strips by `control_ids`.
Time estimate with a 4B 4-bit model: UNVERIFIED (~1-2 s/pass => ~2-3 h for 4,224 passes), well under the ~7 GPU-h ESTIMATE.
