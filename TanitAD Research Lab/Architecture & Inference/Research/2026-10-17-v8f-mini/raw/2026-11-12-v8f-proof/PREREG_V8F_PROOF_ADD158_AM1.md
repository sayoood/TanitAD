# PREREG_V8F_PROOF_ADD158_AM1 — GRID8X20: where the store lives, and its disk floors

Frozen before any tool or data of card ADD158 exists (no store, no run). The card itself (sha256 abcc34b7) stands unchanged except section 1's location and the rules below. Reason (coordinator, 2026-11-28): lever 3's 39 GiB cache moves to E:, which leaves E: near 33 GB free with a 15 GiB floor for lever 3, so the 33.9 GB store cannot go on E:.

## 1. Location, chosen by a rule at build start (measured, not picked after data)

* **Plan C (primary): the store goes on the dev box's NVMe C: at `C:/Users/Admin/grid8x20/`**, if C: has at least 60 GB free when the build starts.
  * Layout and size are unchanged (72 tokens x 1024 fp8 bytes per frame, about 33.9 GB).
  * The training is unchanged from card ADD153: windows drawn uniformly over all fit windows, read through read-only memmaps.
  * NVMe random reads keep the step time close to compute.
* **Plan F (fallback): the store goes on F:** (USB hard disk, 84 GB free, 31.5 MB/s at the card's freeze) at `F:/TanitAD-scratch/v8proof/grid8x20/`, if C: has less than 60 GB free at build start.
  * Random window reads there would take about 4 s per step (seek plus 1.8 MB per window), about 37 h per run, which is not workable.
  * So Plan F trains with **block sampling**. The fit clips are stored in 20 block files of about 200 clips (about 1.5 GB each), read sequentially through a read-only memmap; the commit charge is unchanged. The blocks are visited in a seeded random order per pass, and windows are drawn uniformly within the block in memory for 300 steps.
  * This is a change from card ADD153's uniform sampling, and it is named in the row.
* **E: is not used.**
* **Shrinking was considered and not taken.** A crop-only store (15.1 GB) would drop the primary arm `G25DC`, which keeps the 4x10 context. float16 would double the size. The fp8 bytes are the encoder's own output, kept unchanged.

## 2. Disk floors (refusal, by script)

* **Build start:** at least 60 GB free on C: for Plan C; the store then leaves C: with at least 26 GB. For Plan F, at least 50 GB free on F:.
* **During the build and every training run, a watcher polls the store's drive every 60 s.** Below 15 GB free on C: (Plan C; C: holds the pagefile, which grows under memory pressure) or below 15 GB on F: (Plan F), it stops this card's processes only, and the row reports the stop.
* **Store lifetime:** the store is re-creatable from the clip files (dev-box F: and box 2), so it is not banked. It is deleted by literal path as soon as the last read of the card ends, not only when its rows land, because it takes space on the system drive.

## 3. Cost (revised)

* **Store build (dev-box CPU):** reads the two grids' members from F:, 4.1 MB of `pool4x10` plus about 8.1 MB of the crop rows per clip, so about 56 GB at 31.5 MB/s, about 30 to 50 min. It writes 33.9 GB to C: (Plan C) or F: (Plan F; reading and writing the same disk makes it about 1.5 to 2 h).
* **Training (dev-box RTX 4060, under `devbox_gpu.lock`):**
  * Plan C: about 0.06 to 0.1 s per step for `G25DC` (72 tokens; card ADD153's 40-token head took 0.04 s on the same GPU model), so 30,000 steps take about 30 to 50 min. Each run with its reads takes about 45 to 60 min, and `G25D` about 30 to 40 min. **About 2 to 2.5 GPU hours in all**, plus a 10-min smoke job.
  * Plan F: input-bound, about 104 block visits per run at about 48 s of reading each, so about 1.5 h per `G25DC` run. About 4 GPU hours in all.
  * The smoke job measures the step time first, and the card's 8 h stop rule stands.
* **Queue:** the dev-box GPU queue at this freeze is lever 3's four arms, then card ADD156's 7 runs. This card waits behind them. Its jobs start only when `devbox_gpu.lock` is free and the memory guard of card ADD149 passes (commit available at least about 8.4 GB; 7.4 GB at this freeze).
* **Box 2:** about 3 GB read once (the eval-141 clips and the label file), nothing written. The eval-141 clips and the label file go to the store's drive.
* **HF:** the checkpoints only.
