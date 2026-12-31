# L7-NS-4 Stage B: where the ~85-95 GB lives on the shared A5000 pod (2026-12-05 ~04:00-05:00Z)
Evidence classes: MEASURED (probe on the pod, this session), ESTIMATED, UNVERIFIED. Read-only on the pod except my own folder `/workspace/l7ns4b` (96 kB, deleted at the end). No GPU, no lock, no other session's folder touched. `/workspace/SHARING.md` read first (last edited 12-04 22:07Z).

## 1. Volume size and what is on it
* **Size: 500 GiB, MEASURED by inference, enforcement UNVERIFIED.** `stat -f /workspace` = 131,072,000 blocks x 4096 B = exactly **500.000 GiB** (overlayfs), a round number, as an XFS project quota reports it. A host disk would not be exactly 500 GiB. `df` says the same; I do NOT rely on `df` for *free* space (trap), but I cross-checked its *used* figure against `du` (below): they agree to the system files, i.e. this overlay is the pod's own, not the shared host's.
* **Used (`du -sk`, allocated, one tree at a time, `nice -n 19 ionice -c3`, 03:44Z):**

| tree | GiB | whose (SHARING.md) |
|---|---|---|
| `/workspace/v8proof` | 75.4 | v8proof coordinator (ADD156/ADD174; `cache_union` 58.9, `venv` 8.7, `bank` 4.0, `inputs` 2.3) |
| `/workspace/r8ns` | 41.5 | refcv9 (`navtest` 26.8, `nt` 7.3 incl. A1's 4.7 of checkpoints, `navtrain` 6.6) |
| `/workspace/refe` | 41.4 | REFe (`simscale` 25.2, `frames` 6.0, `gate_l3` 5.0, `run` 2.7, `ckpt` 1.2) |
| `/workspace/ruled` | 20.1 | TanitADRuled |
| `/workspace/venvs` | 6.5 | refcv9 venv (`tanitad-train`) |
| `navsim-thor`, `.cache`, `SHARING.md`, `locks` | 0.02 | refcv9 / shared |
| **sum of trees** | **184.95** | |
| `df` used (whole overlay, incl. `/root`, `/usr`, pip) | 203.99 (03:44Z) / 203.99 (04:50Z) | the ~19 GiB difference is system files |
| **free (statfs avail = df avail)** | **296.0 GiB (318 GB)** | |

## 2. Does ~95 GB fit beside the others' stated needs?
**Yes, with a 3x margin, if the 500 GiB quota is real; it does not fit if the quota were <= ~300 GiB.** Stated needs of the others (SHARING.md): v8proof ADD156/ADD174 = 11 short runs, data already landed (its 10,000-clip HF pull of 208.8 GB is "pulled pod-side and repacked": if it lands in full on top of today's 75 GiB, worst case +130 GiB); REFe Level 3 = checkpoints/run folders only (no new data stated); ruled = CPU readings, no growth stated; refcv9 = navtest outputs already in `r8ns` (Stage B navtest cache, +50 GB, comes only after B-PASS). Worst case free after v8proof's full pull = 296 - 130 = 166 GiB >= Stage B peak ~96 GB. **Verify before the first copy (UNVERIFIED how):** RunPod console, pod `9iz85jrx82kak1`, "Container disk / Volume" size (the PI or any session with the console); or `runpodctl get pod 9iz85jrx82kak1`. A write test of mine would not show a quota without risking the others' disk, so I did none.

## 3. Disk timeline (ESTIMATED from the build plan's per-token sizes and from linear scaling of what is on the pod; GB, decimal)
Per-token cache 2.08 MB (plan sec. 2, from shapes). The pod already holds, for the 2,089-token sample's 30 logs: `frame_bank` 3.7 GB (1.77 MB/token), `navsim_logs` 0.43 GB (38 pickles), `nsdata` 1.8 GB, `nsexp` 0.96 GB (metric cache) -> scaled to 15,000 tokens / 600 logs: frames ~26.6, log metadata ~6.7, metric cache ~6.9 = **~40 GB of label inputs, UNVERIFIED (scaling, not a measurement)**; the plan did not count them.

| step | where | adds | cumulative (Stage B only) | then frees |
|---|---|---|---|---|
| 0 A1 EMA-12,478 + code + argv | pod (my folder; or read `r8ns/nt/runs/nt-a1-s0/ckpt_ema_12478.pt` in place: **md5 0dcb5056cde01233cb43185d52cb0118 verified on the pod**, 403 MB) | 0.4 | 0.4 | |
| 1 bank 5,000 cache (dev box, device rule) + fans/labels/redump | dev box -> pod | 10.4 + 4.5 | 15 | |
| 2 sample caches, s0 + s1 (4,178 tokens, dev box, C-FAN on the 4060) | dev box -> pod | 8.7 | 24 | |
| 3 label inputs for 600 logs (frames, logs, metric cache) | Thor -> pod | ~40 | 64 | |
| 4 fan + q + cache pass, 15,000 new tokens (A5000) | pod | 31.2 | **~95 peak** | |
| 5 labels (fan scoring, CPU) | pod | <1 | | frames + logs + metric cache **-40 after labels AND cache pass are verified** -> ~55 |
| 6 step-0 fixture (200 tokens, all fp32) | pod | 0.8 | ~56 | |
| 7 training (5 folds + full, B-s0 + B-RED, then B-s1): checkpoints | pod | 5.6 | **~62 steady** | |
| 8 OOF passes + the reader | pod | < 1 | ~62 | |
After B-PASS: navtest cache +50 GB (24,292 token-seeds) -> ~112, still inside 296 GiB. Everything in this table is Stage B's own and goes under `/workspace/l7ns4b/`. At the end the cache (52 GB) is deletable once the verdict is banked (it is re-creatable only by re-running steps 1, 2, 4; bank first, delete second, per the delete rule).

## 4. Which step runs where
| step | pod | elsewhere | why |
|---|---|---|---|
| cache pass for the 5,000 existing tokens | no | **dev box 4060**, shared dev-box GPU lock, ~1.3 GPU-h (0.511 s/token) | K5: labels come from dev-box fans; the fan must be bit-exact (C-FAN) on the same device class. Needs ~10.4 GB on C: (18 GB free now). Sample caches (8.7 GB) after that one is shipped and deleted. |
| sample caches (2 x 2,089) | no | dev box, same reason | C-FAN on sample s0/s1 |
| cache pass + fan + q for 15,000 new tokens | **yes** | | one pass on one device: fan, labels, cache are one object (0.25 s/token = ~1.0 GPU-h) |
| 600-log labels (metric cache 13 CPU-h + scoring 4.9 + decode 1.1 = ~19 CPU-h) | **yes**, <= 3 workers | | the 40 GB of inputs do not fit the dev box (C: 18, E: 4, F: 6.8 GB free) and Thor has 35 GB and is busy; ~6-7 h wall at 3 workers, in competition with ruled's <= 4 processes |
| training, OOF, B-HO passes, reader `main` | **yes** (the cache is read at ~16 MB/step) | | cache must sit beside the trainer |
| A-SUB refit on the 20,000-token nested folds (~5 CPU-h, attribution (c)) | no | **dev box or Thor CPU** (inputs are fans + labels, ~3 GB) | spares the pod's 4 visible cores (`nproc` 4; cgroup quota 765000/100000) |
| frames/logs for the 600 logs | | **Thor -> pod** copy (card item 5: after E3's scored read ended; a pod-side public download is a PI decision) | |

## 5. GPU-h on the pod and the priority rules
* **Pod GPU total ~1.9-2.4 GPU-h ESTIMATED**: fan+cache pass 1.0 (rate MEASURED 0.25 s/token), training ~0.5-1.0 (plan: 7,500 steps, ~0.15 s/step, **UNVERIFIED until the G-LIVE smoke**), OOF 0.3, held-out B reads ~0.1 (cached scene tensors; forward only). The dev-box cache passes add ~1.3 GPU-h + sample on the 4060. Total GPU ~4-4.5 (the plan's 3.5-4.5 holds).
* **Rules (SHARING.md):** every unit under `flock /workspace/locks/gpu.lock`; check `PRIORITY_refcv9` (absent at 04:50Z) and `nvidia-smi` compute apps inside the lock; exit fully when the file appears. Order agreed: (1) `PRIORITY_refcv9` holds, (2) short jobs <= 2 h, (3) long jobs in <= 1 h units. **Stage B is class (2)**: cut the cache pass into 4 units of ~16 min, training into <= 1 h units (resumable by saved step), OOF one unit. REFe Level 3 (lowest priority; units of 20 steps = ~41 min, 180 s gap between units) and the C1 SimScale dump (<= ~45 min blocks, 180 s gaps) hold the flock in between: **ESTIMATED wall 0.5-1 day** for ~6 units, because each waits out the current holder and `flock` has no priority. Probe at 04:50Z: GPU 13.3 GB used, 100 % util (REFe L3), pod uptime 4.4 days.
* **Not covered by SHARING.md today:** no dated Stage B section. The MM posts one before the first unit (planned blocks, folder `/workspace/l7ns4b/`, stop = touch `PRIORITY_refcv9`).
* **Budget:** the pod runs anyway (0.34 USD/h, 56.71 USD at 12-03 21:11Z per SHARING.md, INHERITED); Stage B's pod GPU share ~2.4 h = ~0.8 USD marginal, i.e. no new pod cost. Neither stream stops the pod without telling the others.

## 6. What must be copied to the pod, and from where
| item | size | from | how / blocker |
|---|---|---|---|
| A1 EMA-12,478 | 0.4 GB | already on the pod (`r8ns/nt/runs/nt-a1-s0`, md5 verified) | copy or read in place (refcv9's tree: read only) |
| the 5,000-token cache + the redump fans/q/masks + labels (`l7ns2_work/fans` 2.2 GB, `l7ns4_work/redump` 2.1 GB, scores 0.08 GB) | 10.4 + ~4.5 GB | dev box | **home -> pod push: SHARING.md forbids it (saturated uplink; Drive sync stays on, PI ruling). It needs a PI exception, as v8proof's 25 GB (12-03) and ruled's 682 MB (12-04) had.** Alternatives: dev box -> private HF repo (PI's paid account; HF storage was full 11-26 and purged: check headroom) -> pod-side pull (pod downloads are allowed); or Thor as relay (SHARING.md: the Thor -> pod copy was "currently slow" on 12-03). |
| the sample caches (s0, s1) | 8.7 GB | dev box | same route; ships after the bank-5k cache |
| the sample's per-candidate scores, tokens | 0.04 GB | dev box (`scores_devsample_s{0,1}`) or the pod's `r8ns/nt/x2x3/sample/scores` (**same E-NS-HEAD scores are already on the pod**; confirm sha before preferring it) | small |
| the 600 logs' frames + logs + metric cache | ~40 GB | Thor (v2ep copy) | no GPU; card item 5 route; link reported slow (SHARING.md 12-03); duration UNVERIFIED |
| `l7ns4_data.py` kit paths (`D.kit()`: L7-NS-2/3 build dirs, `fan_headroom.py`, `navsim_ci.py`) | < 0.1 GB | the pod already has `r8ns/x2x3kit/fanhead/*` (E-NS-HEAD) | set `L7NS4_KIT`-style paths in the argv builder |
| Stage B code + argv + the sealed amendment | < 1 MB | git (pod has no git creds: tar over ssh) | one tar stream |

## 7. Risks named
1. Quota unverified (section 2). 2. The ~40 GB of label inputs are a scaling estimate; measure with `du` on 3 of the 600 logs before copying. 3. The ~19 GB dev-box -> pod move is the long pole and needs a PI exception. 4. GPU wait behind REFe L3 (~69 GPU-h queued) and the C1 dump: wall time, not GPU-h. 5. Pod CPU is 4 visible cores shared by ruled (<= 4 procs), REFe (~5.5 cores held by `l3_train.py` at the card read) and any label workers: labels of 19 CPU-h may take 1-2 days wall if contended. 6. Cache must be deleted by literal path and banked-first when done (delete rule 2).
