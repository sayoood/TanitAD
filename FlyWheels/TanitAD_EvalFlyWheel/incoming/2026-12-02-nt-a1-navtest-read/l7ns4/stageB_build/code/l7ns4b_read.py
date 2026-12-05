"""l7ns4b_read -- L7-NS-4 Stage B reader extension (PREREG_L7NS4_TRAINHEAD.md sec. 9.2, 10).  Pure functions + ``assemble``; NOT to be run before the Stage B amendment is sealed.

Re-uses Stage A's pure pieces unchanged (``l7ns4_read``: c_id, c_form, c_red, c_untr, ho_cell, a_ho_bars, per_term_auc_top16, pin_hgb).  Adds: the three Stage B controls (C-STEP0, C-FROZEN,
C-PASS), the B bars, and the sec. 9.2 outcome table.  It REFUSES to draw an outcome while any control is missing or FAILED (INVALID).  Tier stamp as Stage A.

NOT built here (named for the MM, none moves a bar): the ``main`` that loads the Stage B run directories (models/, oof_*.npz, cv_select_*.json) and the sample / navtest cache and calls
``assemble``.  The Stage A ``main`` shows the pattern (``l7ns4_read.main``); its wiring depends on the cache locations the MM chooses (BUILD_PLAN sec. 6).
"""
from __future__ import annotations

import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import l7ns4_read as RA  # noqa: E402
import l7ns4_stats as ST  # noqa: E402

CONTROLS_B = RA.CONTROLS + ("C-STEP0", "C-FROZEN", "C-PASS")
CV_MIN_G_B = 3.0
STEP0_TOL = 1e-5


def c_step0(q_online: np.ndarray, q_ref: np.ndarray, tol: float = STEP0_TOL) -> dict:
    """The copy at step 0, fed the emitting pass's OWN input waypoints, vs A1's dumped q: max abs <= 1e-5 (200 bank tokens, both seeds: pass the concatenation)."""
    d = np.abs(np.asarray(q_online, np.float64) - np.asarray(q_ref, np.float64))
    scale = float(np.abs(np.asarray(q_ref, np.float64)).max())
    # judged on the card's ABSOLUTE bar; ``max_abs_q`` / ``rel`` are reported because fp32 rounding alone is ~3 ulp = 1.1e-5 once |q| reaches ~57 (MEASURED on the rig, BUILD_PLAN sec. 5)
    return {"pass": bool(float(d.max()) <= tol), "max_abs": float(d.max()), "tol": tol, "n_tokens": int(len(q_online)), "max_abs_q": scale, "rel": float(d.max() / max(scale, 1e-30))}


def c_frozen(before_sha256: str, after_sha256: str, ckpt_before: str | None = None, ckpt_after: str | None = None) -> dict:
    """A1's pinned source tensors (and, if given, the checkpoint file) hash equal before vs after training."""
    ok = before_sha256 == after_sha256 and (ckpt_before is None or ckpt_before == ckpt_after)
    return {"pass": bool(ok), "before": before_sha256, "after": after_sha256}


def c_pass(gate_evidence: dict) -> dict:
    """The gate's G-PASS evidence (shared pass == N separate runs, bit-identical) and its regression arm (RED) as recorded in the token's checks."""
    ok = gate_evidence.get("G-PASS", {}).get("status") == "PASS" and gate_evidence.get("G-PASS/regression", {}).get("status") == "FAIL"
    return {"pass": bool(ok), "G-PASS": gate_evidence.get("G-PASS", {}).get("status"), "regression": gate_evidence.get("G-PASS/regression", {}).get("status")}


def b_cv_bars(G: dict, lo: dict, F_train: float, paired_vs_a: dict, guard_ok: dict) -> dict:
    """Sec. 9.2 B-CV: (a) both seeds' cv5m G_cv CI-lo > 0; (b) min G_cv >= max(3.0, 2 x F_train); (c) paired G_cv(B) - G_cv(A refit on the same 20,000-token folds, nested) CI-lo > 0 on
    both seeds; (d) GUARD (none of NC, DAC, TTC, EP, C separated worse, OOF, either seed)."""
    a = all(lo[s] is not None and lo[s] > 0 for s in (0, 1))
    b = min(G[0], G[1]) >= max(CV_MIN_G_B, 2.0 * F_train)
    c = all(paired_vs_a[s]["lo"] is not None and paired_vs_a[s]["lo"] > 0 for s in (0, 1))
    d = all(guard_ok[s] for s in (0, 1))
    return {"a": bool(a), "b": bool(b), "c": bool(c), "d": bool(d), "all": bool(a and b and c and d), "F_train": F_train}


def b_ho_bars(cells: dict, F_train: dict, F_inf: dict, guard_ok_train0: dict, paired_vs_a: dict) -> dict:
    """B-HO = A-HO unchanged (4 cells: every G >= 1.0, lower bound > 0, G > 2 x max(F_train, F_inf), GUARD on training-seed-0 cells) PLUS paired G_ho(B) - G_ho(A) > 0 in all 4 cells
    (reported with CIs; not each separated).  ``paired_vs_a[(train_seed, inf_seed)]`` = {'delta', 'lo', 'hi'}."""
    base = RA.a_ho_bars(cells, F_train, F_inf, guard_ok_train0)
    pos = {f"train{k[0]}_inf{k[1]}": {"delta": v["delta"], "lo": v.get("lo"), "hi": v.get("hi"), "gt_0": bool(v["delta"] > 0)} for k, v in paired_vs_a.items()}
    all_pos = bool(len(paired_vs_a) == 4 and all(v["gt_0"] for v in pos.values()))
    return {**base, "paired_vs_A": pos, "paired_all_gt_0": all_pos, "all": bool(base["all"] and all_pos)}


def draw_outcome_b(controls: dict, cv: dict, ho: dict) -> dict:
    """Sec. 9.2 in the table's LISTED order: INVALID (a control missing or FAILED) > B-PASS (B-CV and B-HO) > B-CV-ONLY (B-CV holds, B-HO fails) > B-NULL ((a) or (b) fails, or (c) fails)
    > B-ADVERSE ((d) fails).  ``d_also_fails`` is reported on B-NULL because the card does not say which row wins when (d) fails together with (a), (b) or (c) (a choice listed for the MM)."""
    bad = [c for c in CONTROLS_B if c not in controls or not controls[c].get("pass")]
    if bad:
        return {"outcome": "INVALID", "failing_or_missing_controls": bad, "next": "amend, re-read; no bar moves"}
    forbid = "a G that clears its bar while the guard fails is NOT a pass; a sample pass with a CV failure is NOT a pass"
    if cv["all"] and ho["all"]:
        return {"outcome": "B-PASS", "next": "ONE navtest read of B (sec. 12); then Stage C (scoring-trunk LoRA) as the next capture lever, own amendment", "forbidden_reading": forbid}
    if cv["all"]:
        return {"outcome": "B-CV-ONLY", "next": "the defect is transfer to never-trained logs: (1) a bank from A1's 9,359-step snapshot (dev box + pod, no new data); (2) a held-out-log bank needs "
                "frames of the 38 selection-scan logs = a pod-side public OpenScene download = a PI decision", "forbidden_reading": forbid}
    if not (cv["a"] and cv["b"]) or not cv["c"]:
        return {"outcome": "B-NULL", "d_also_fails": bool(not cv["d"]), "next": "the frozen scene tensors do not carry the margin: Stage C (gradient into a scoring copy of the trunk), blocked on GPU "
                "priority = a PI decision; REFe Level 3's verdict beside as a prior, never a gate", "forbidden_reading": forbid}
    return {"outcome": "B-ADVERSE", "next": "Hydra W re-weighting on B's OOF table (sec. 9.3), then re-read B-HO under it", "forbidden_reading": forbid}


def assemble(controls: dict, cv_inputs: dict, ho_inputs: dict) -> dict:
    """``cv_inputs`` = kwargs of b_cv_bars, ``ho_inputs`` = kwargs of b_ho_bars."""
    cv = b_cv_bars(**cv_inputs)
    ho = b_ho_bars(**ho_inputs)
    return {"tier": RA.TIER, "B_CV": cv, "B_HO": ho, "controls": controls, "outcome": draw_outcome_b(controls, cv, ho)}
