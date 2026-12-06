# HANDOFF -- refcv10 P4 part 1 (dose controller). State: part 1 DONE, part 2 (wiring) NOT started.

Files (all UNSTAGED, uncommitted; MM lands):
- `F:/p4dose/tree/stack/tanitad/refs/refcv10_dose.py` (module; imports `tanitad.train.map_dose_ctl` maths only)
- `F:/p4dose/tree/stack/tests/test_refcv10_dose.py` (24 passed, 2.8 s)
- `F:/p4dose/pkg/P4_AUDIT.md`, `P4_DESIGN.md`, `HANDOFF.md`

Run: `CUDA_VISIBLE_DEVICES=-1 C:/Users/Admin/venvs/tanitad/Scripts/python.exe F:/p4dose/run_py.py -q -p no:cacheprovider --basetemp=F:/p4dose/bt F:/p4dose/tree/stack/tests/test_refcv10_dose.py` (wrapper puts the F: tree first and asserts `tanitad.__file__`).

Key findings: box slots unread on A1X-C (W-BOX wire OFF, absent from argv); "traj share 1.1 %" is a NORM RATIO (1/(1+93)), the projection share is ~0.03 % (ESTIMATED); A1X-C does not even separate traj/agent/box3d in `--grad-share-terms`.

Next step (a fresh agent / MM): (1) land the module+test, run the suite on the real tree; (2) hop 0 of P4_DESIGN.md: measure projection shares on an A1X-C checkpoint; (3) wire per P4_DESIGN.md items 1-9 (needs owner of refc_v3_train.py / launch_gate.py).
Not done / unverified: real-term convergence of the N-term Jacobi update (synthetic only); the full-suite run; lander checks (path length, CRLF: files written LF).

Scratch to delete later (deletes were not attempted): `F:/p4dose/tree` (0.16 GB stack export, re-creatable from the tip by `git archive`), `F:/p4dose/bt` (pytest basetemp), `F:/p4dose/run_py.py`. Copy the module, test and `pkg/` out first: they are the only copies.
