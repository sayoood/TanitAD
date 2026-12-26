# K0-POD: backend B_POD reproduces A0 on the registered navtrain sample (PASS)

**Rule:** AMENDMENT_ACK_X2X3_ADDENDUM2_POD.txt P4, landed 11b0ba9c before any number. A0's B_POD PDMS on the registered navtrain sample (2,089 tokens) must lie within ±1.36 of Thor's banked value at EACH inference seed. The band is inclusive.

**Tier:** NAVSIM v1.1 PDMS, T1-family open loop, navtrain registered sample, backend B_POD. A CONTROL, never a navtest number. **Evidence class:** MEASURED, `K0_POD.json`.

| seed | Thor banked (`r8sel_wmod2_DEC_*`) | B_POD (`r8sel_a0pod_*`) | pod − Thor | within ±1.36 | per-token agreement (beside, no bar) |
|---|---|---|---|---|---|
| s0 `R8_LEGAL` | 76.3621 | 76.5229 | +0.1629 | yes | 0.5562 |
| s1 `R8_LEGAL_s1` | 75.6804 | 75.7525 | +0.0725 | yes | 0.5716 |

- **Reader control.** `k0pod_check.py` uses `x2_read.read_arm`, i.e. navsim_bars8 plus the scorer's count guard. On Thor's banked CSVs it reproduces the registered 76.36 / 75.68. All four count guards read PASS.
- **Deliberate regression (dev box, before this read).** With 120 tokens zeroed on s0, the check reads FAIL (70.76).
- **Per-token agreement is ~56 %.** Across GPUs (Thor Orin to RTX A5000) the planner's per-token outputs differ: the sampling planner picks differently per token. The means differ by less than Thor's own inference floor for A0, which is 0.68. This is why ADDENDUM2 P3 re-runs EVERY paired arm on B_POD and never pairs pod rows with Thor rows.
- **Run history.**
  - Rolls: 2026-12-03 00:41–00:58Z (`pod_k0.out`, `cuda_controls.json`, seam manifests).
  - The first scoring failed before scoring anything. The pod's navsim-cpu venv lacked Thor's `zz_nuplan_devkit.pth` / `zz_navsim_v2_devkit.pth`, and 9 helper pins differed.
  - Fixed to Thor's exact site-packages listing. navsim-thor was verified byte-identical: 1,600 files, per-file md5.
  - Re-scored 01:02–01:15Z with `pod/pod_k0_rescore.sh`; the rolls were unchanged.
- **Consequence.** B_POD is admissible for the X2 / X3 reads. The selection rolls (`pod/sel_chain.sh`) start when the A1 checkpoints land.
