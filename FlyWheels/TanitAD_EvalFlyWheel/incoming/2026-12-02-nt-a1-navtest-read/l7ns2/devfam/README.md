# L7-NS-2 four-families step on the dev box (CPU, ~15 s per seed)
Beside item, never deciding. Compares re-ranker pick vs A1's own pick against the human log on the DEV-BOX sample fans (paired episode-cluster bootstrap, 30 logs, 2089 tokens).

Files: merge_seams.py (chunk seams -> one seam in merged-fan token order, re-read verified), devfam.py (mkseam + families per seed), l7ns0_mkseam.py / fan_headroom.py / paired_families_navsim.py (UNCHANGED copies from the pod kits; D line rewritten into a copy by devfam.py), ctl.py (reads control/smoke JSON).

Real run (after the read writes picks):
    set CUDA_VISIBLE_DEVICES=-1
    C:/Users/Admin/venvs/tanitad/Scripts/python.exe devfam.py --py C:/Users/Admin/venvs/tanitad/Scripts/python.exe --picks-dir <read out dir> --out-dir <out>/families --seeds s0,s1
Needs <read out dir>/picks_train0_s0.npz (+ _s1.npz). Output: families_l7ns2_minus_own_<sd>.json, seam_*.npz, logs. The merged seam is made automatically if absent (written next to the merged fan: fans/sample[_s1]/seam_R8_LEGAL[_s1].npz).
Picks must come from the DEV-BOX fans: mkseam refuses (ZZL7NS0SEAM_REFUSE_sel_idx_differs_from_fan, rc 12) if picks' sel_idx differs from the dev fan's. Do NOT use --smoke-rebase-sel for the real read.

Options: --smoke-rebase-sel (smoke with picks from other-device fans: keeps pick_idx, replaces sel_idx), --control-own (picks = own sel_idx; every delta must be exactly 0).

Smoke (s0, L7-NS-1 pod picks rebased; candidate idx on dev fans = smoke only): smoke_s0/. 9 of 2089 pod sel_idx differ from dev-fan sel_idx (cross-device), hence the rebase. Control: control_s0/ -> 12/12 cells delta, lo, hi exactly 0, status OK. Tool's own controls P1/P2/P3 pass in both.
Families present: ADE, longitudinal, lateral, tactical. UNAVAILABLE (tool's reason): strategic (NavSim scores none, no strategic output on the bridge; n=2089) and longitudinal.distance_keeping (no lead-agent track on the NavSim bridge; n=2089).

UNVERIFIED: s1 never run (fan/chunks not yet present; path names built per spec: fans/sample_s1/fan_R8_LEGAL_s1.npz, sample_s1_chunks/c*/seam_R8_LEGAL_s1.npz); merge_seams --suffix _s1 untested. Smoke numbers are not results.
