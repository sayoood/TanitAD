# HANDOFF -- SCR-REWEIGHT build (build agent, 2026-12-13)

State: card DRAFT + kit built and CPU-tested; **nothing launched anywhere** (no pod, Thor or box 2 command except read-only probes).
Where: `C:/Users/Admin/scrrw/FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-12-13-scr-reweight/` (same repo-relative path as the target; NOT `git add`ed: the only reachable repos are E: (forbidden to this agent)
and the shared mirror whose index other landers sweep). Land it with the coordinated lander.

Sources the tests need beside the kit (re-creatable by `git -c core.autocrlf=false archive origin/agent/arch-inf-20260803 <path>`):
`.../2026-12-02-nt-a1-navtest-read/fanhead/` and `.../2026-12-10-r10scr-attr/` (the derivation reads them; in the repo they are already there).

Exact next steps (MM):
1. Read `PREREG_SCR_REWEIGHT.md` sec. 11 (open questions Q1-Q5), decide, seal (`PREREG_SCR_REWEIGHT.sha256.txt`).
2. `python -I code/build_scr_scripts.py` must print `ZZBUILD OK`; `python -I -m pytest -q tests` (CUDA_VISIBLE_DEVICES=-1) must be green.
3. Stage A per `RUNBOOK_SCR.md` sec. 3 (needs `GO_SCRRW.txt`).

Nothing pending in this agent: the fit-time measurement was done (RUNBOOK sec. 7) and its scratch deleted. No process of this agent is left running.

## MM 2026-12-13
Card sealed, kit corrected (C4, `python -I` import, mask test; 76 tests) and landed. Next step: the PI's answer on stage A; then RUNBOOK sec. 3.
