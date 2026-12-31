# PREREG R10-RL stage 0: the training-free probe

**SEALED by the MM on 2026-12-13, before any probe run exists.** It replaces section 3 of `PREREG_R10RL_DRAFT.md`. The bars are unchanged from that draft. The pilot (sections 4 to 8 of the draft) is NOT sealed and needs its own go.
A run needs the PI's go first. This file is not a go.

## 1. Question
Can reinforcement training of A1X-C's plan generator work at all? Three things must hold, and all can be read without training: the sampler gives a learning signal, better plans are within its reach, and the frozen features can tell which small change helps.

## 2. Base checkpoint
* **A1X-C:** `nt-a1x-cont-s0/ckpt_ema_21837.pt`, sha256 `028659cc1ae4fc0ba351394547d7cf5a407fd47f4c0becb3242a2c2ab3a63d29`; `config.json` `37681efdb43a61b7cbc0a00db8fbda0341620e431a808610230209097a95c203`.
* **Exception, fixed now:** if R10-BEV's sealed navtest read is LEVER-PASS before the first probe run, the base is R10-BEV's checkpoint of that read. Then the pick control (C1) uses that checkpoint's own sample scores. Any other R10-BEV outcome keeps A1X-C.

## 3. Data (built and checked before this seal; sha256)
| set | content | sha256 |
|---|---|---|
| sample | the registered 2,089 navtrain selection tokens; **30 logs from 7 drives** | sorted tokens `9dd68698659ec73c131b677120c45fa6f385ea058d4a055f7378f4c13f46d707` |
| RL-HOLD | **108 logs, 15 whole drives**, 8,358 clips. Never fitted on | `41cab8e47183706efcc65319a016924dce29bf5d81e0070f4ec6ecfc23c31b1d` |
| pool | 91,042 eligible clips; the first 5,000 / 10,000 / 20,000 by sha256 of the token (nested) | `POOL_TOKENS_5000.json` `8dcd790c39a29b05...`, `_10000` `99b5ec721e3943a3...`, `_20000` `7cf2fc35c5a7e4c0...` |
| pool inputs | the 20,000 records cut from `a1_inputs.json.gz` | `9df84f724e31e885...` |
| human plan | 2,089 of 2,089 tokens; equal to the devkit's human poses to 7e-15 m at 0.5 to 4 s; 26 tokens with a constant-velocity tail at 5 or 6 s | `67f603804e302b245f0248153860998747cb286ebf99b3f454a512a3f7d93d7e` |

* All 99,400 pool clips have a metric cache. No pool clip shares a log **or a drive** with RL-HOLD or the sample.
* **Change from the draft, made before any run:** RL-HOLD was 100 single logs. Drawn that way, its logs came from 61 drives and all 61 also had logs in the pool. It is now drawn by whole drive: drives in sha256 order of their name until at least 100 logs are held.
* Both inference seeds (`R8_LEGAL`, `R8_LEGAL_s1`) on the sample; seed 0 on the pool. Navtest is never opened.

## 4. Controls. If one misses, nothing below it is read
| id | control | must read |
|---|---|---|
| **C1 known value** | the probe's own PDMS of A1X-C's pick against the banked NAVSIM scores of the same checkpoint, seed by seed (`check-pick`) | means within 0.446 points; mean absolute difference per clip at most the one between the two banked seeds (2.469); the pick scored twice gives one number. Banked means: 90.486 / 90.138 |
| **C2 parity (P0)** | zero exploration gives the deployed 149 plans on 64 clips per seed | bit-identical |
| **C3 human plan** | the real driver's path through the same labeller (`check-human`) | NC = 1 and DAC = 1 on at least 95 % of clips. If it misses, R1 has no verdict |
| **C4 shuffle** | L1 refitted on shuffled pool labels | does not pass |
| **C5 leak** | a planted true label is found; no real feature is flagged; no shared log between fit and read | as written |

C1 is run after the first seed of the sample, before anything else is launched.

## 5. Measurements and bars
| id | measurement | pass |
|---|---|---|
| **R1 signal** | share of the 20 groups (token x candidate, 4 chains) with any non-zero advantage | at least **30 %** at one of the three doses |
| **R2 reach** | best of 16 samples of the picked candidate minus the pick, in PDMS points. An oracle, never a capability | at least **+2.0** at both seeds. The chosen dose is the smallest that passes R1 and R2 |
| **L1 direction** | from frozen features, predict which of 8 small moves of the pick helps; apply the best predicted one, or stay; score it with the simulator | gain at least **+1.0** and the log-cluster lower bound above 0 at 98.3 % (three models, Bonferroni) |

* L1's models: ridge (penalty 1,000), boosted trees (80 rounds), one-hidden-layer network (256). Inputs: the last-layer query at the pick, the plan, 4 rank-key gaps. Fitted on pool clips only. Moves at 4 s: +-0.75, +-1.5, +-3.0 m along; +-0.4 m across.
* Curve: gain at 20,000 fit clips minus gain at 10,000. "Still rising" means at least +0.2.
* Known before sealing, on A1 (post hoc, 5,000 clips): ridge +0.72 [-0.14, +1.80]. The bars were set after seeing it.

## 6. Outcomes, committed now
| outcome | next |
|---|---|
| all pass | ask the PI for the pilot |
| C1 or C2 misses | build or backend defect. Fix it. Not a reading of the model |
| R1 or R2 misses at all doses | **no pilot.** Next arm: regress each top-16 candidate towards its better fan neighbours. The labels exist |
| R2 passes, L1 misses, curve still rising | the pilot is allowed; the MM decides and says why. A probe's negative is not a proof |
| R2 passes, L1 misses, curve flat | **no pilot on this checkpoint.** Next: this same probe on R10-BEV's checkpoint if it was not the base; otherwise the fan-neighbour arm |
| an input or control missing | NO VERDICT for the rows that need it. Never a pass |

## 7. Estimator and what it answers
Paired log-cluster bootstrap, 2,000 draws, seed 0: "would another draw of logs say this?". The sample has only 7 drives, so the interval says little about other drives. It does not answer "would another training run say this?": nothing is trained. NAVSIM v1.1, non-reactive open loop, T1 family.
The four metric families are not reported here. The probe trains nothing and proposes no plan for driving; every sub-score of PDMS is banked per clip.

## 8. Cost and stop
At most **3 Thor GPU-h** (ESTIMATED 2 to 2.5). Stop and ask again if the first progress lines read above 1.5 s per clip on the sample or 0.4 s per clip on the pool. It runs after the armed Thor queue and never in front of S3.

## 9. What not to conclude
* A pass does not show that RL improves driving. It says a pilot is worth its cost.
* R2 is an oracle: it picks with the true score.
* A miss speaks for this checkpoint, this sampler and these features only.
