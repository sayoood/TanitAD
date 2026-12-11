# PREREG_V8F_PROOF_ADD172 — FINELABEL: does training on the 0.1 s lead rows let the 8x20 grid head read the lead's acceleration on eval-141?

Frozen before any tool of this card exists, before any label of it is built and before any number of its arms. Open at this time: row 231 (card ADD158 with amendments 1 and 2, `GRID8X20-CARRIED`: the `G25DC` head reads the lead's acceleration at r 0.375 and 0.364 held out, and at 0.277 and 0.288 on eval-141, under the 0.30 the forecast consequence needs). Tier **T0** (a head on cached tokens of logged frames; it says what the tokens allow, not what a model does with them); never driving performance. Asked by the coordinator 2026-12-02 18:40Z as the cheaper of the two levers card ADD158 section 5 named (the finer label; more labelled clips would need a new token encode and is not chosen now). Row 249, hold 178.

## 0. Facts measured at this freeze (no outcome data; file schemas and counts only)

* **The 0.1 s lead rows already exist on box 2, from the same obstacle join as the labels in use.**
  * `D:/tanitad/data/v9/lead_train4572.npz` (sha256 25494fd9b490c2e4, the file of cards ADD150 to ADD158): 849,263 rows over 4,427 clips, fields `sha12, k, has, lead, gap, tg, s, v`, frame k on the 0.1 s clock (k 1 to 208), 50.0 % of rows at odd k. Its meta names the obstacle join md5 401c9c3119a50632.
  * `D:/tanitad/data/v9/lead_eval139.npz` (sha256 d59e1c74654f6279): 26,394 rows over 139 clips, the same fields and the same join md5, 50.0 % odd k.
* **The labels in use read only the even rows.** `leadspeed.token_labels` keeps k = 2j (the 0.2 s token clock) and drops every odd row. The closing (gap rate) is the least-squares slope of the gap over a trailing run of up to 5 token frames (0.8 s) with steps of at most 3.0 m and at least 3 frames; the acceleration read A compares lead speed v + closing at frame f and f - 5 (1 s). Eval-141's labels come from `join_eval141.npz` (sha256 f0ea722f59c1a4d8), which holds the gap on the token frames only.
* **Eval coverage of the fine rows:** 139 of the 141 eval clips; the other 2 have no 0.1 s rows.
* **Box 2:** D: 49.37 GB free at this freeze; `D:/tanitad/cache_full/train` (4,572 clips, manifest 661f5d4578a462a0) and `D:/tanitad/cache/eval` are local. ADD158's tools are in `D:/tanitad/grid8x20/tools`. Its store was deleted after row 231. The dev-box marker `C:/Users/Admin/box2_ship/BOX2_BUSY.txt` is held by card ADD171's diag171 job at this freeze.
* **ADD158's measured pace on box 2:** `G25DC` 0.587 and 0.612 s/step (4.89 h and 5.10 h of training per run), store build 70 min.
* **Determinism (MEASURED 2026-11-09, box 2, head and wm-only training):** two runs with the same argv and seed gave bit-identical tensors. A replicate at the same seed therefore measures determinism, not run-to-run noise.

## 1. The fine label (CPU, dev box; built after this freeze, before any run)

* **Definition.** For each token frame j (k = 2j), presence and gap are unchanged (the k = 2j row, as `token_labels`). The **fine closing** is the least-squares slope of the gap over the trailing rows k = 2j, 2j - 1, ..., 2j - 8 on the 0.1 s clock: the same 0.8 s span as the coarse run of 5 token frames, with twice the points. A row counts if `has` = 1, `lead` = 1 and 0 <= gap <= 60 m. The run stops at the first absent row or at a step above 1.5 m between neighbouring rows (the coarse 3.0 m per 0.2 s, halved), and needs at least 5 rows (0.4 s, the coarse minimum of 3 frames). The change label d(j) = closing(j) - closing(j - 5) is unchanged (1 s).
* **Train and held-out:** from `lead_train4572.npz`. **Eval:** from `lead_eval139.npz` for the 139 clips that have it.
* **Written:** `rulefc/finelabel/FINELABEL.json` with the label hashes, row counts, and the finite-frame counts of closing and of A for the coarse and the fine label per split, beside ADD158's (held-out n_S 11,623, n_A 10,325; eval-141 n_S 3,430, n_A 3,035). These numbers go into a note `PREREG_V8F_PROOF_ADD172_N1.md`, frozen with its sha256 before the box-2 chain starts. The note changes no rule of this card.
* **Label controls** (all must pass, or no run starts):
  * l1, identity: the fine-label code, given only the even rows, the 0.2 s step, the 3.0 m step limit, a run of 5 and a minimum of 3, reproduces `token_labels`' closing exactly (NaN in the same places, values equal to 1e-12) on every train clip.
  * l2, eval agreement: on the 139 clips, every token frame present in both `join_eval141.npz` and `lead_eval139.npz` has the same gap to 0.01 m, on at least 99 % of those frames; presence agrees on at least 99 %.
  * l3, the label moved: the fine d differs from the coarse d on more than 0 % of the fit frames where both are finite (it is a different label), and the coarse arm's training targets equal the coarse labels exactly (0 differing frames; the zero control).
  * l4, coverage: the fine label has a finite A on at least 90 % of the frames where the coarse label has one, held out and on the 139 eval clips.

## 2. Arms (box 2, ADD158's store, head and training unchanged except the training label)

Card ADD158's `G25DC` head (72 tokens: the 4x10 grid + the 32-token 8x20 crop; one LayerNorm + Linear per token type; ADD153's `K25D` temporal stack, H 25), 30,000 steps, batch 64, AdamW 1e-3, cosine decay to 1e-4, read of record at 30,000 steps, the split of card ADD150 (seed 148: 3,984 fit, 443 held out):

| arm | training label (closing and d targets) | training seed |
|---|---|---|
| `F25DC_s148` | fine (section 1) | 148 |
| `F25DC_s149` | fine | 149 |
| `R25DC_s150` | coarse (ADD158's exactly) | 150 |

* Presence and gap targets are unchanged in every arm.
* `R25DC_s150` is the **replicate**: ADD158's arm at a third seed. Seed 150 and not 148, because a same-seed replicate on box 2 is bit-identical (section 0) and would read a noise floor of 0.0. With ADD158's `G25DC_s148` and `_s149` it gives three coarse-label runs, so the run-to-run spread of the coarse arm is measured, and each fine arm is paired against the coarse arm **at its own seed** (ADD158's heads, banked in the private HF dataset at `grid8x20/add158_G25DC_s148/` and `_s149/`, sha256 checked against row 231's save records).
* Order: `F25DC_s148`, `F25DC_s149`, `R25DC_s150`, then the read job (section 3).

## 3. Reads

Every read uses the five heads `F25DC_s148`, `F25DC_s149`, `R25DC_s150`, `C25DC_s148` and `C25DC_s149` (C = ADD158's `G25DC`), on the same clips and frames, in one read job.

* **R1, the read of record (decides every name and the consequence): ADD158's reads unchanged.** The coarse label, the held-out 443 clips and the eval-141 clips; S, A (record), A_floor and dA_floor (paired clip-cluster bootstrap, 2,000 resamples, seed 151); beside: A_derived, A_rel, A_lab2. The bars are ADD158's.
* **R2, committed beside:** the same reads against the fine label, held out and on the 139 eval clips with fine rows (`eval-139`).
* **Label effect:** for each seed s in 148, 149, dA = A(F25DC_s) - A(C25DC_s), paired clip-cluster bootstrap on the same frames, 2,000 resamples, seed 152, on R1 and on R2, held out and on eval.
* **Run-to-run floor N:** on the same read and window, the largest pairwise |A| difference among the three coarse runs (`C25DC_s148`, `C25DC_s149`, `R25DC_s150`).
* **Label reliability (names nothing):** the Pearson r between the coarse and the fine label accelerations on frames where both are finite, held out and on eval-139.
* **Reproduction control (k-repro):** the read job's R1 values for `C25DC_s148` and `_s149` equal row 231's GRID.json values (held-out and eval-141 A within 1e-4). It shows that the rebuilt store and the read path match ADD158's.
* Beside, from each training run's own GRID.json: the pairing against card ADD153's `K25D` at the same seed (as ADD158; `R25DC_s150` against `K25D_s148`, naming nothing).

## 4. Controls (must pass before a name is given)

* c1 to c7 of card ADD158 (with its c5 and k1 to k3 at the store build) in every training run.
* l1 to l4 (section 1); k-repro (section 3).
* c8, the training label reached the loss: at step 1 the batch's closing and d targets equal the arm's declared label (fine for `F`, coarse for `R`), and for `F` they differ from the coarse label on at least one window of the batch where both are finite. The `R` arm's difference count is exactly 0.
* c9: the planted read on the fine label (label passed as the head's output) gives S = A = 1.000 on R2.

## 5. Names and consequence (committed before any number)

* **Per run (R1):** `FINELABEL-CARRIED` if held-out A >= 0.30 and the 95 % lower bound of held-out dA_floor > 0; `-SPEED-ONLY` if not carried and S >= 0.30; `-NOT-CARRIED` otherwise. The same name is read on eval-141.
* **Card name:** that of the `F25DC` pair when both seeds agree, `FINELABEL-SEED-SPLIT` otherwise.
* **Label effect named (`LABEL-LEVER`)** only if, on R1 eval-141, dA's lower bound > 0 at both seeds **and** both mean dA exceed the floor N. On R1 held out the same test is reported beside. Otherwise the label effect is "within the run-to-run floor" with its values.
* **Consequence (bar 0.30 on eval-141, both seeds, R1):**
  * (a) R1 eval-141 A >= 0.30 with dA_floor lower bound > 0 at both `F25DC` seeds: the fine-label head's acceleration is the input of card ADD144's constant-acceleration forecast in a reader-form rule arm. That is a successor card (build, rollouts on box 2, the PI's go).
  * (b) R1 short, but R2 on eval-139 clears the same bar (A >= 0.30, dA_floor lower bound > 0) at both seeds: the R1 shortfall is named with its value and the head is **not** the forecast input under this card. The R2 pass says the coarse label caps the read. Whether the 0.1 s read may decide the forecast input changes the committed bar and is the PI's call; the successor card for ADD144 is written ready, waiting only on that ruling.
  * (c) Neither passes, `LABEL-LEVER` named: the finer label helps but does not reach the bar. Next lever: more labelled clips (a data card: a token encode of further PhysicalAI train clips with the fine label kept), a PI decision for disk and box-2 time.
  * (d) Neither passes and no label effect: the label is not what holds eval-141 under 0.30 on this split. Next lever: the same data card. The eval-141 deficit then sits with the clips (ADD158: every head and the ego-only floor read about 0.09 lower on eval-141 than held out).
* `R25DC_s150` names nothing for the consequence; it is the replicate.

## 6. Four families

* **LONGITUDINAL:** this card reads only longitudinal perception quantities at T0 (the lead's closing S, its 1 s change of speed A, gap MAE, presence AUC). The family's driving metrics (target-speed accuracy, headway, time gap, TTC) need a rollout: not read, n = 0.
* **LATERAL:** not read. The head has no lateral output and there is no rollout; n = 0.
* **TACTICAL:** not read. No manoeuvre or goal output and no rollout; n = 0.
* **STRATEGIC:** not read. No route or strategic output and no rollout; n = 0.

## 7. Cost and compute

* **Labels:** dev-box CPU, minutes; the two label files (14.2 MB) are copied from box 2 read only.
* **Box 2 only** (no pod, no HF spend, no dev-box GPU). The chain is ADD158 amendment 2's: it takes the box-2 lock; the store is rebuilt from `D:/tanitad/cache_full/train` and `D:/tanitad/cache/eval` into `D:/tanitad/grid8x20/{train,eval}` (about 34 GB) with the start rule (>= 42 GB free) and the 6 GB floor; a floor watcher stops only the chain's own child processes.
* **No smoke job:** the store, head and trainer are ADD158's and its measured pace stands. Instead, the chain starts no further run if a finished run's pace exceeds 0.80 s/step (6.7 h per run); the remaining runs then wait for the PI.
* **Estimate at ADD158's pace:** build 1.2 h, three runs 15.3 h, the read job under 0.5 h; about 17 h of box 2.
* **Start:** only after the dev-box marker `C:/Users/Admin/box2_ship/BOX2_BUSY.txt` is gone (diag171 first). A dev-box launcher waits for that, writes its own marker, starts the chain detached, and removes its own marker on DONE or STOP.
* **After the last read:** the store is deleted by the chain by literal path, sizes logged (re-creatable from `cache_full`). The nine heads are banked from the dev box to the private HF dataset (`grid8x20/add172_<run>/`, Xet off, sha256 verified). No .pt or .npz is landed.
