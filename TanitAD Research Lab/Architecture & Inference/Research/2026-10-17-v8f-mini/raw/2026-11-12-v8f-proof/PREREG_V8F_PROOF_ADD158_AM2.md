# PREREG_V8F_PROOF_ADD158_AM2 — GRID8X20 runs on box 2: where the store lives, its source, and its disk rules

Frozen before the build reads any clip on box 2 (no box-2 store, no run of this card exists at this time). The card (sha256 abcc34b7) and amendment 1 (sha256 705e395d) are not edited. This amendment replaces only what it names: the store's location, the source of its clips, the disk rules and the GPU line. Estimator, arms, seeds, reads, controls, names, consequence and bars of the card stay as written.

Reason (coordinator, 2026-12-01; the PI said "Yes, move to box 2"): on the dev box the build under amendment 1's plan C stopped at its floor ("FLOOR: 14.9 GB free < 15", `C:/Users/Admin/grid8x20/BUILD.json`), its partial store has been cleared from C:, and the dev box is memory-bound by another session's training. Box 2's D: now has 48.9 GB free.

## 1. Location and source (measured at this freeze; no outcome data)

* **Location:** box 2, `D:\tanitad\grid8x20\` (layout and store format unchanged: 72 tokens x 1024 fp8 bytes per frame, one `.u8` and one `.v` file per clip, `STORE_MANIFEST.jsonl`, `BUILD.json`). About 33.9 GB. Nothing is written outside `D:\tanitad\grid8x20\` and `D:\tanitad\tmp`.
* **Disk:** D: is NTFS on a USB hard disk (Seagate Backup+), 1.0 TB, 52.45 GB free at this freeze. It is the disk the clips already sit on.
* **Source: box 2's own files, read only. No clip is pulled from the dev box.**

| source | box-2 path | measured at this freeze |
|---|---|---|
| corpus clips | `D:\tanitad\cache_full\train` | `manifest.jsonl` sha256 661f5d4578a462a0, equal to the dev box's `speedread/cache/train` manifest and to the card's corpus manifest id. 4,572 records, 4,572 clip files, 0 missing, 0 size differences from the manifest, total 95,523,283,980 bytes (the dev box manifest sums to the same). md5 of 12 clips drawn with seed 158 equals the manifest md5 for all 12. |
| eval-141 clips | `D:\tanitad\cache\eval` | 141 clips, 2,946,721,169 bytes, manifest sha256 78631f832d73afdb (the card's value); the build checks the md5 of all 141. |
| labels | `D:\tanitad\data\v9\lead_train4572.npz` | sha256 25494fd9b490c2e4 (the card's value) |
| eval join | `D:\tanitad\rhacc10k\pins\join_eval141.npz` | sha256 f0ea722f59c1a4d8 (equal to the dev box's) |

* So the same 4,427 labelled clips (3,984 fit, 443 held out, seed-148 split of card ADD150) and the 141 eval clips are built from the same bytes as under amendment 1. The build checks all of this again (sha256 pins, corpus clip sizes against the manifest, a 12-clip md5 sample, the eval md5 of all 141, controls k1, k2 and c5) and writes it to `BUILD.json`.

## 2. Start rule and floor (refusal, by script)

* **Start rule:** at least **42 GB free on D:** when the build starts (store 33.9 GB, which includes the eval-141 store files, plus about 8 GB for checkpoints, logs and `tmp`). It is measured once and written to `RULE.json` (`"plan": "B2"`, or `"STOP"` with nothing read).
* **Floor watcher:** the chain polls D: every 60 s and, below **6 GB free**, stops this card's own process tree only and writes `runs/FLOOR_STOP.txt`. The row then reports the stop.
* **Store lifetime:** the store is re-creatable from the clip files, so it is not banked. After the last read of the card the chain deletes `D:\tanitad\grid8x20\train` and `D:\tanitad\grid8x20\eval` by literal path, but only if all three runs gave a result without an error; their sizes are logged in `runs/DELETED_STORE.txt`. If a run gave no result, the store stays for a resume and the handoff says so.

## 3. GPU, lock and safe mode

* **GPU:** box 2's RTX 4060 8 GB, the same GPU model as the dev box used by card ADD153 and amendment 1. **No batch or precision change is made:** batch 64, the head and its numerics as card ADD153's `K25D` (30,000 steps, AdamW 1e-3 with cosine decay to 1e-4).
  * The head is about 0.6 MB and a batch is 64 windows x 25 frames x 72 tokens x 1024 in fp8 on the host; neither needs more than 8 GB. If a run still raises a GPU out-of-memory error, it stops and reports. A batch or precision change would need its own amendment, written before the data of that run.
* **One job at a time:** the chain writes `D:\tanitad\grid8x20\BOX2_BUSY.txt` (an exclusive create, content kept in memory) in place of the dev box's `devbox_gpu.lock`, and starts nothing if any other `BOX2_BUSY*` file exists. The dev box's `BOX2_BUSY.txt` convention is also kept: the launching session writes `C:\Users\Admin\box2_ship\BOX2_BUSY.txt` and removes only its own file at the end. The chain removes only its own lock, by exact content match.
* **Safe mode (operational, not part of the experiment):** the settings the box-2 jobs use: 4 threads, AVX2 only, `TEMP` on `D:\tanitad\tmp`, started as `start /b /wait /belownormal /affinity FF`. The PI's own processes are not touched.
* **Memory guard of card ADD149:** unchanged (commit available at least 5.5 GB + clips + 2.5 GB, the store read through read-only memmaps); the build is paced by a 6.5 GB commit guard as under amendment 1. Box 2 has 31.9 GB RAM.

## 4. Smoke projection rule (decided here, before any data)

* The card's smoke job runs first on the box-2 store (each arm 200 steps on 100 fit, 20 held-out and 10 eval clips). **The 8-hour cap of the card and amendment 1 is kept**, and now counts box-2 GPU hours.
* **D: is a USB hard disk, not the dev box's NVMe.** The card's uniform sampling of windows over all fit windows stands unchanged in this amendment. If the smoke's projection of the card exceeds 8 h (random 1.8 MB window reads from a hard disk are the likely cause), the chain stops with the store kept, writes `STOP.txt` (`smoke-stop`), and the PI is asked. A different sampling (blocks, as amendment 1's Plan F) is a change of the card and is not made here; it would need its own amendment.

## 5. Everything else

* Order, seeds, reads, controls c1 to c7 and k1 to k3, names, the consequence and its bar of 0.30 on eval-141 at both `G25DC` seeds are those of the card. Rows 231 (and 232) and hold 171 stay as the card names them.
* **HF:** no token exists on box 2. The checkpoints (`head_10000.pt`, `head_20000.pt`, `head_30000.pt`, about 0.6 MB each) are copied to the dev box by sftp and banked from there to the private dataset (`grid8x20/add158_<run>/`), as amendment 1 banks them.
* **Tools:** copies of amendment 1's tools with paths and the floor changed to this amendment and the box-2 lock in place of the dev box's (`F:/TanitAD-scratch/v8proof/rulefc/grid_b2/`, shipped to `D:\tanitad\grid8x20\tools\`). The originals in `rulefc/grid/` are untouched. Each tool's sha256 is written to its `BUILD.json` / `GRID.json`.
* **Cost:** the build reads about 56 GB (the 4x10 and 8x20 members of each clip) and writes 33.9 GB on the same USB disk; its duration is measured, not assumed. Training time is what the smoke projects. No dev-box GPU or disk is used.
