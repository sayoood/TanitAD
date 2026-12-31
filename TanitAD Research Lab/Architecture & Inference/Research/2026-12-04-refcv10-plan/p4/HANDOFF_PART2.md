# HANDOFF: refcv10 P4 part 2 (trainer wiring of ShareDoseController), built on F:/p7fin/tree (tip 21b631d2 stack)

State: BUILT, TESTED, NOT staged/committed/pushed. Nothing else to do except land the MANIFEST.

## Flags (all default OFF; `--r10-dose-terms` unset = nothing built)
- `--r10-dose-terms` (None) comma list of traj, agent, box3d, map_hires, tac_v6, r10_bev_sem, r10_wps
- `--r10-dose-band` ("0.05,0.15"), `--r10-dose-every` (250), `--r10-dose-w-hi` (None; bare number or name=value,...; `traj` MUST be named; default cap 100, min 0.01)
- `--r10-dose-damping` (1.0)  <- a 5th flag, not in the brief: a hard-coded damping would be a lever not in argv. Registry pin is therefore 368 -> 373.

## Manifest (F:/p7fin/tree/ -> repo path, same path; line endings)
- stack/tanitad/train/r10_dose_wire.py (NEW, CRLF)
- stack/tests/test_r10_dose_wire.py (NEW, CRLF)
- stack/scripts/refc_v3_train.py (CRLF)   stack/scripts/launch_gate.py (CRLF)
- stack/tanitad/train/grad_share.py (LF)  stack/tests/test_declared_vs_built.py (CRLF)  stack/tests/test_r9_e1_bx_arms.py (LF)
- stack/tests/test_r10_bev_dose_ctl.py (CRLF; test_H pin: TERMS now ends ("r10_bev_sem","r10_wps"))
- stack/tests/test_launch_gate_k2dc_cost.py (CRLF; one regex gained the 3-way merge_ctl_cost form)
Edit scripts used: F:/p7fin/patch_trainer.py, patch_lg.py, patch_gs.py (anchor-exact).
No eval-loader twin needed: the controller is train-only and builds/changes no module or parameter (`_w_*` are plain attributes).
Resume: strict; one exemption = a head set's own warm restart (R10-SCR/BEV/WPS with new keys). A dose-only arm starts from `--init-from`, not a ckpt.pt.
Logs: F:/p7fin/logs_p4/base (baseline), logs_p4/new2 (patched).
