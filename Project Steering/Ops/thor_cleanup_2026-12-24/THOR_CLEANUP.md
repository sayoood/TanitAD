# Thor clean-up, 2026-12-24

PI request: "Free space o the thor to have more room, identfiy ol unused stuff". Free space went from 21 GB to 57 GB (part A) and then to 100 GB (part B, `df -h`).

**Method (MEASURED).** 834,373 files (725 GB) were hashed on Thor and compared with every object on the pushed branch (git blob id) and with all files of our Hugging Face account (sha256). Last read and last write times were taken before the hashing. Not scanned: the image frames and score cache in use (`nt/v2ep_a1`, `navtrain_full`), the Python environments, `hact`, and the sibling project `tanit-astra-research`.

## Done: part A, 38.2 GB

| what | GB | proof |
|---|---:|---|
| 64 old code trees (test-suite pairs, launch trees set aside, gate copies), not written for 14 days, not read for 7 | 26.1 | every file is on GitHub |
| a full copy of our git repository (`r9e3/gate3/mm_d1/git.git`) | 9.7 | 132,010 of 132,011 objects are on GitHub; the last one is an empty test commit |
| 6 archives of old gate folders | 2.4 | every file inside is on GitHub or beside it in the unpacked folder |

Script `thor_clean_A.sh`, output and file list on Thor in `/home/nvidia/thor_cleanup_2026-12-24/` (`MANIFEST_A.tsv.gz`: path and blob id of 182,874 files, sha256 05a6d32c2c29f5a61e08e9a4964a0527f2d1ab78c1b21f1caa88798c514695dd). Restore with `git archive <commit> stack taniteval`. Verdicts, results and logs beside the trees were kept.

## Done on the PI's go: part B, 46.3 GB. No copy elsewhere, cannot be undone

PI, 2026-12-24T10:44Z: "Delete 46 GB". 44 of 44 items deleted, output in `B.out` on Thor.

| what | GB | note |
|---|---:|---|
| B1: 40 weight files of start tests and failed starts | 18.4 | they hold no result; a start test makes them again |
| B2: `refcv8_r1/cache`, `refcv8_wpd/cache` | 20.8 | intermediate features of experiments finished in October; results are in `out` |
| B2: `bx_0252/*/shards` | 7.1 | intermediate files of the visibility labels; the finished label files are kept |

`thor_clean_B.sh` refuses to run without the PI's go in `GO_THOR_CLEAN_B.txt`; the go names the sha256 of the script.

## Unused, not proposed yet

| what | GB | why it stays for now |
|---|---:|---|
| SAM3 map trial variants (`sam3map/<scene>_*`) | 14.2 | no copy; belongs to the map-label work |
| old run weights that are also on Hugging Face (`nt-a1-s0`, `nt-a1x-cont-s0` without `ckpt_ema_21837.pt`, `nt-r10rl-s0`, `r9e3-K2DC02`, refcv7) | about 11 | can go at any time; still used as comparison models |
| raw window dumps of the R9 reads (`r9e1`, `r9e2`, `r9e3`, `r9dump`, `l7cap`) | about 30 | the only copy behind landed results |
| refcv6, refcv7 and refcv8 weights without a copy on Hugging Face | about 14 | only copy as far as checked; upload first |

## In use, must stay

* `data/physicalai-b1-w120-416x1024cyl` (393 GB in 10^9 bytes): named in the settings of the approved veto-RL run; 83 of its files were read 4 to 5 days ago. It could be built again from the Hugging Face training corpus, which takes hours.
* `nt/v2ep_a1` (102), `navtrain_full/metric_cache_navtrain` (37), `navtest/frame_bank` (23), `navtrain/navsim_logs` (14): the frames, scores and logs of the NAVSIM work.
* `data/sam3_gt_v3` (20): map labels named in the veto-RL settings; also on Hugging Face.
