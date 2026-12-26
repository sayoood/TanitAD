"""l7ns4b_read -- L7-NS-4 Stage B reader extension (PREREG_L7NS4_TRAINHEAD.md sec. 9.2, 10).  Pure functions + ``assemble``; NOT to be run before the Stage B amendment is sealed.

Re-uses Stage A's pure pieces unchanged (``l7ns4_read``: c_id, c_form, c_red, c_untr, ho_cell, a_ho_bars, per_term_auc_top16, pin_hgb).  Adds: the three Stage B controls (C-STEP0, C-FROZEN,
C-PASS), the B bars, and the sec. 9.2 outcome table.  It REFUSES to draw an outcome while any control is missing or FAILED (INVALID).  Tier stamp as Stage A.

v2 (2026-12-05) ADDS, below the v1 functions: control writers (``make-control``: C-REACH, C-LEAKIN, C-PASS, C-STEP0), the pure read ``read_all`` and ``main`` (loads the run directory,
the sample caches and the controls; refuses without the seal sha256).  Usage: ``l7ns4b_read.py main <flags>`` | ``l7ns4b_read.py make-control <flags>``; every flag required.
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


# ===================================================================================================================== v2: control writers, the pure read, and ``main``
# Added 2026-12-05 (Stage B read build).  Everything above is Stage B build v1, unedited.  Layout:
#   * control WRITERS (``make-control``): C-REACH, C-LEAKIN (static + dynamic), C-PASS, C-STEP0  -> control.json, so no control is hand-assembled at read time (Stage A hand-built two);
#   * ``read_all``: the PURE read over arrays (tested on synthetic inputs, every sec. 9.2 row reachable);
#   * ``main``: loads the run directories, the sample caches and the controls, calls ``read_all``, writes ``L7NS4B_VERDICT.json``.
import argparse  # noqa: E402
import builtins  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402

import l7ns4_head as H  # noqa: E402

SEAL_CARD = "0eacfe751096e7c5497d5c067ac7ab2aea6c0e2f52df32aa153e5479d5527424"      # PREREG_L7NS4_TRAINHEAD.md (the amendment that pins Stage B carries its own sha, passed at read time)
GATE_PROFILES_B = ("l7ns4-b-s0red", "l7ns4-b-s1")
CHECKS_B_LITERAL = ("G-HYG", "G-DVB", "G-LIVE", "G-CLOCK", "G-EVAL", "G-CKPT", "G-PASS", "G-SUITE")    # pinned against ``l7ns4b_gate.CHECKS_B`` by test_read_v2
EVIDENCE_KEYS_B = (("ARGV",) + CHECKS_B_LITERAL + tuple(f"{c}/regression" for c in CHECKS_B_LITERAL) + ("G-LIVE/regression_detach", "G-LIVE/regression_nodropout"))
LEAKIN_FILES = ("l7ns4_data.py", "l7ns4_head.py", "l7ns4_train_a.py", "l7ns4b_train.py", "l7ns4b_cache.py", "l7ns4b_scoredec.py")
STEP0_BASE = 117                                                      # A1's own split: base candidates [:117], extras [117:] (refc.py:2784-2814)


def sha256_file(p: str) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


# --------------------------------------------------------------------------------------------------------------------- control writers (pure given their inputs)
def c_reach_from_evidence(evidence: dict) -> dict:
    """``evidence`` = {profile: the gate's evidence_<profile>.json dict}.  PASS iff, for every Stage B profile, every EXPECTED key is present, every check is PASS and every regression arm
    (any key containing ``/regression``, INCLUDING ``G-LIVE/regression_detach`` / ``_nodropout``) is FAIL.  (Stage A's hand-built rule used ``endswith('/regression')`` and would have
    called the two extra G-LIVE arms 'must PASS' -- fixed here.)"""
    per, ok = {}, True
    for p in GATE_PROFILES_B:
        e = evidence.get(p)
        if e is None:
            per[p] = {"missing_profile": True}
            ok = False
            continue
        missing = [k for k in EVIDENCE_KEYS_B if k not in e]
        wrong = [k for k, v in e.items() if (v.get("status") != "FAIL") == ("/regression" in k)]
        per[p] = {"n_checks": len(e), "missing_keys": missing, "wrong_status": wrong}
        ok &= not missing and not wrong
    return {"pass": bool(ok), "source": "gate evidence_*.json: every check PASS, every /regression* arm FAIL, every expected key present", "per_profile": per}


def c_leakin_static(code_dir: str, files=LEAKIN_FILES) -> dict:
    import l7ns4_data as D
    errs = []
    for f in files:
        try:
            D.assert_no_scorer_imports(os.path.join(code_dir, f))
        except (AssertionError, OSError) as x:
            errs.append(str(x))
    return {"pass": not errs, "files": list(files), "errors": errs}


class _PathGuard:
    """Makes every path under ``forbidden`` unreadable for the duration of a ``with`` block (open / os.stat / listdir / scandir / exists), RECORDING each attempt."""

    def __init__(self, forbidden: str):
        self.forbidden = os.path.normcase(os.path.abspath(forbidden))
        self.attempts: list = []

    def _bad(self, p) -> bool:
        try:
            q = os.path.normcase(os.path.abspath(os.fspath(p)))
        except TypeError:                                                         # a file descriptor
            return False
        return q == self.forbidden or q.startswith(self.forbidden + os.sep)

    def __enter__(self):
        g = self
        self._saved = (builtins.open, os.stat, os.listdir, os.scandir, os.path.exists)
        o_open, o_stat, o_ls, o_sc, o_ex = self._saved

        def wrap(fn):
            def inner(p, *a, **k):
                if g._bad(p):
                    g.attempts.append(str(p))
                    raise PermissionError(f"C-LEAKIN: {p} is unreadable (metric-cache path made unreadable)")
                return fn(p, *a, **k)
            return inner
        builtins.open, os.stat, os.listdir, os.scandir = wrap(o_open), wrap(o_stat), wrap(o_ls), wrap(o_sc)
        os.path.exists = lambda p: (g.attempts.append(str(p)) or False) if g._bad(p) else o_ex(p)
        return self

    def __exit__(self, *e):
        builtins.open, os.stat, os.listdir, os.scandir, os.path.exists = self._saved
        return False


def c_leakin_dynamic(build, forbidden_dir: str) -> dict:
    """Sec. 10 C-LEAKIN dynamic half: ``build()`` returns the feature array; run it normally and again with ``forbidden_dir`` (the metric-cache path) made unreadable.  PASS iff the two
    outputs are bit-identical AND the builder never tried to touch the path.  A builder that reads the cache either raises under the guard or yields different bytes."""
    x1 = np.asarray(build())
    guard = _PathGuard(forbidden_dir)
    try:
        with guard:
            x2 = np.asarray(build())
        same = bool(x1.shape == x2.shape and x1.dtype == x2.dtype and x1.tobytes() == x2.tobytes())
        err = None
    except Exception as e:                                                        # noqa: BLE001 -- the builder died on the unreadable path: that IS the leak
        same, err = False, f"{type(e).__name__}: {e}"
    return {"pass": bool(same and not guard.attempts), "bit_identical": same, "attempts_on_forbidden_path": guard.attempts, "error": err, "forbidden_dir": forbidden_dir,
            "scope": "the feature builder over dumped fan/q arrays with the metric-cache directory made unreadable (python-level guard: open/stat/listdir/scandir/exists)"}


def c_step0_fixture(template, reader, n: int, n_base: int = STEP0_BASE, tol: float = STEP0_TOL, bs: int = 4) -> dict:
    """C-STEP0 from the all-fp32 step-0 fixture: the copy at step 0 (``template`` = a fresh ``ScoreDec`` from A1's EMA) fed the emitting pass's own input waypoints ``x_in149`` through A1's
    OWN split passes (``forward_split``) vs A1's dumped ``q_ref149``.  MUTATION: candidate rows permuted -> must FAIL.  ``reader.get(ix, fields)`` gives float tensors."""
    import torch
    q_on, q_ref = [], []
    fields = ["x_in149", "kv", "cond", "agents", "agent_pad", "bev", "phi149", "t", "q_ref149"]
    with torch.no_grad():
        for a in range(0, n, bs):
            sc = reader.get(np.arange(a, min(n, a + bs)), fields)
            q_on.append(template.forward_split(sc["x_in149"], sc["kv"], sc["cond"], sc["agents"], sc["agent_pad"], sc["bev"], sc["phi149"], sc["t"].reshape(-1), n_base).numpy())
            q_ref.append(sc["q_ref149"].numpy())
    q_on, q_ref = np.concatenate(q_on), np.concatenate(q_ref)
    main_ = c_step0(q_on, q_ref, tol)
    mut = c_step0(q_on, np.roll(q_ref, 1, axis=1), tol)
    return {**main_, "pass": bool(main_["pass"] and not mut["pass"]), "main_pass": main_["pass"], "mutation_rows_permuted_fails": bool(not mut["pass"]), "mutation_max_abs": mut["max_abs"],
            "n_base": n_base}


def c_pass_live(code_dir: str) -> dict:
    """Optional LIVE re-run of the C-PASS identity on the gate's own 16-20-token toy fixture (needs the tip's stack/ and L7NS4_LAUNCH_GATE_DIR): shared pass vs N separate runs
    bit-identical, and the own-fold-update regression RED."""
    import l7ns4b_gate as GB
    d = GB.toy_data()
    ok = GB.pass_check(d["cfg"], d)
    bad = GB.pass_check(d["cfg"], d, regression=True)
    return {"pass": bool(ok["status"] == "PASS" and bad["status"] == "FAIL"), "identity": ok["status"], "regression": bad["status"]}


def make_control(gate_dir: str, code_dir: str, out: str, seal: str, *, step0=None, builder=None, forbidden_dir: str | None = None, live_pass: bool = False) -> dict:
    """Write ``control.json`` = {C-REACH, C-LEAKIN, C-PASS, C-STEP0} + the seal.  ``step0`` = (template, reader, n) or None (-> the control is written as MISSING -> INVALID, never as PASS)."""
    if len(seal) != 64:
        raise SystemExit("REFUSED: no sealed-card sha256")
    ev = {}
    for p in GATE_PROFILES_B:
        f = os.path.join(gate_dir, f"evidence_{p}.json")
        if os.path.exists(f):
            ev[p] = json.load(open(f, encoding="utf-8"))
    ctl = {"seal_sha256": seal, "C-REACH": c_reach_from_evidence(ev)}
    st = c_leakin_static(code_dir)
    if builder is not None and forbidden_dir:
        dyn = c_leakin_dynamic(builder, forbidden_dir)
        ctl["C-LEAKIN"] = {"pass": bool(st["pass"] and dyn["pass"]), "static": st, "dynamic": dyn}
    else:
        ctl["C-LEAKIN"] = {"pass": False, "static": st, "dynamic": "NOT RUN (no builder / metric-cache path given): the control is incomplete, so it does not pass"}
    cp = c_pass({k: {"status": v.get("status")} for p in GATE_PROFILES_B for k, v in ev.get(p, {}).items() if k.startswith("G-PASS")})
    # both profiles' evidence must agree (a pass in one and a missing one in the other is not a pass)
    both = all(c_pass({k: {"status": v.get("status")} for k, v in ev.get(p, {}).items() if k.startswith("G-PASS")})["pass"] for p in GATE_PROFILES_B)
    ctl["C-PASS"] = {**cp, "pass": bool(both), "profiles": list(GATE_PROFILES_B)}
    if live_pass:
        lv = c_pass_live(code_dir)
        ctl["C-PASS"]["live_toy"] = lv
        ctl["C-PASS"]["pass"] = bool(ctl["C-PASS"]["pass"] and lv["pass"])
    ctl["C-STEP0"] = c_step0_fixture(*step0) if step0 is not None else {"pass": False, "reason": "NOT RUN: no step-0 fixture given"}
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    json.dump(ctl, open(out, "w", encoding="utf-8"), indent=1, default=str)
    return ctl


# --------------------------------------------------------------------------------------------------------------------- the pure read
FAMILIES_B = {
    "LONGITUDINAL": {"status": "PARTIAL", "rows": "EP / TTC / NC / C sub-score deltas (the guard terms) and the paired families tool's speed MAE, along-track, accel MAE",
                     "distance_keeping": {"status": "UNAVAILABLE", "reason": "no lead-agent track on the NAVSIM bridge (TTC is the nearest computable proxy, never reported as headway)", "n": 0}},
    "LATERAL": {"status": "COMPUTED", "rows": "DAC / DDC / NC / C sub-score deltas and the paired families tool's cross-track, heading, yaw rate, curvature"},
    "TACTICAL": {"status": "COMPUTED", "rows": "selection quality: G / H_top16, picks changed, own-gated tokens rescued, per-term within-token AUC on the top-16"},
    "STRATEGIC": {"status": "UNAVAILABLE", "reason": "NAVSIM scores no strategic decision, A1 runs --no-strategic, the bridge exports none", "n": 0},
}


def decision_cell(cvsel: dict) -> dict:
    """Which cv5m cell the in-pool bars (a)-(d) read.  Sec. 7: the chosen ELIGIBLE cell.  If none is eligible the arm IS A1 for every later (held-out) read, but the in-pool bars still
    need a G and a guard verdict -- sec. 9.4 ('a G that clears its bar while the guard fails is NOT a pass') presupposes G is computed there -- so they read the best cell with CI-lo > 0
    ignoring the guard (its ``guard_ok`` then decides (d)), else the best cell overall.  A reading choice, listed for the MM (amendment choice 15); no bar moves."""
    tab = cvsel["table"]
    key = lambda c: (-round(float(c["gain"]), 12), -float(c["m"]), int(c["epoch"]))             # noqa: E731
    ch = cvsel.get("full_model_cell")
    if ch is not None:
        row = [c for c in tab if int(c["epoch"]) == int(ch[0]) and float(c["m"]) == float(ch[1])][0]
        return {"cell": (int(ch[0]), float(ch[1])), "how": "cv5m-eligible", "row": row}
    pos = sorted([c for c in tab if c["lo"] is not None and c["lo"] > 0], key=key)
    if pos:
        r = pos[0]
        return {"cell": (int(r["epoch"]), float(r["m"])), "how": "no eligible cell; best CI-lo>0 cell with the guard ignored (guard_ok decides (d))", "row": r}
    r = sorted(tab, key=key)[0]
    return {"cell": (int(r["epoch"]), float(r["m"])), "how": "no cell with CI-lo > 0; best cell overall (bar (a) fails on it)", "row": r}


def tactical_report(Y16: np.ndarray, pos: np.ndarray, own_pos: np.ndarray) -> dict:
    ar = np.arange(len(pos))
    pd = Y16[..., 6]
    h = float(100.0 * (pd.max(1) - pd[ar, own_pos]).mean())
    g = float(100.0 * (pd[ar, pos] - pd[ar, own_pos]).mean())
    gated = pd[ar, own_pos] == 0.0
    return {"G": g, "H_top16": h, "captured_share": (g / h if h else None), "picks_changed": float((pos != own_pos).mean()), "own_gated_tokens": int(gated.sum()),
            "own_gated_rescued": int((gated & (pd[ar, pos] > 0.0)).sum())}


def _pos_from_scores(S, valid, own_pos, m, kp):
    return H.pick_positions(np.asarray(S)[:, :kp], valid[:, :kp], m, own_pos)


def read_all(*, cfg, bank: dict, oof: dict, cvsel: dict, a_refit_pick: dict, sample: dict, predict_ho, a_ho_pick: dict, controls: dict, ci, red_cvsel: dict | None = None, untr_S0=None) -> dict:
    """The sec. 9.2 read over arrays.

    ``cfg`` BCfg-like (k_pick, k_train, m_grid, saved_steps, n_folds).  ``bank``: Y [T, K, 7] top-K true labels, valid, own_pos, logs, idx [T, K] candidate ids, pdms149 [T, 149], sel [T].
    ``oof[sd][step]`` out-of-fold scores [T, K]; ``cvsel[sd]`` the cv_select json; ``a_refit_pick[sd]`` [T] candidate id of A-SUB refit's nested pick.
    ``sample[ins]``: same keys as ``bank`` (+ tokens).  ``predict_ho(ts, ins, step)`` -> {"S": [N, K], "P": [N, K, 6] or None}.  ``a_ho_pick[(ts, ins)]`` [N] candidate id of A's pick.
    ``controls``: all INPUT controls (sec. 10) already judged; this function adds C-ID / C-FORM / C-RED / C-UNTR from the arrays.  Returns the verdict dict (INVALID if any control fails)."""
    kp = cfg.k_pick
    Y16, own, valid16, logs, idx, pd, sel = bank["Y"][:, :kp], bank["own_pos"], bank["valid"][:, :kp], bank["logs"], bank["idx"], bank["pdms149"], bank["sel"]
    T = len(own)
    ar = np.arange(T)
    h_top = float(100.0 * (Y16[..., 6].max(1) - Y16[ar, own, 6]).mean())
    out = {"tier": RA.TIER, "estimator": "paired log-cluster bootstrap, B 2000, seed 0 (would another draw of LOGS say this); training variance F_train = |G(seed0) - G(seed1)|; "
           "inference variance F_inf = |G(s0) - G(s1)| (sample only)", "H_top16_bank": h_top, "n_tokens_bank": int(T), "n_logs_bank": int(len(set(map(str, logs))))}
    # ---- B-CV (cv5m, 5 folds, not nested; sec. 6.2, 7)
    G, lo, gok, paired, cell_rows = {}, {}, {}, {}, {}
    for sd in (0, 1):
        dc = decision_cell(cvsel[sd])
        step, m = dc["cell"]
        pos = _pos_from_scores(oof[sd][step], bank["valid"], own, m, kp)
        res = ST.eval_cell(Y16, pos, own, logs, ci)
        row = dc["row"]
        if row.get("gain") is not None and abs(float(row["gain"]) - float(res["gain"])) > 1e-6:
            raise SystemExit(f"REFUSED: seed {sd}: the OOF table's gain at {dc['cell']} ({res['gain']}) differs from cv_select.json ({row['gain']}): the two files are not from one run")
        G[sd], lo[sd], gok[sd] = res["gain"], res["lo"], res["guard_ok"]
        pick_b = idx[ar, pos]
        gap_b = 100.0 * (pd[ar, pick_b] - pd[ar, sel])
        gap_a = 100.0 * (pd[ar, a_refit_pick[sd]] - pd[ar, sel])
        paired[sd] = ST.boot_mean(gap_b - gap_a, logs, ci)
        cell_rows[sd] = {"decision_cell": list(dc["cell"]), "how": dc["how"], "cv5m_chosen": cvsel[sd].get("full_model_cell"), **{k: v for k, v in res.items()}}
    F_train_cv = abs(G[0] - G[1])
    cv = b_cv_bars(G, lo, F_train_cv, paired, gok)
    out["B_CV"] = {"G_cv": cell_rows, "paired_vs_A_refit": paired, "bars": cv}
    # ---- B-HO (the 4 cells; the full-bank model at the cv5m-chosen cell, identity if none)
    hot, aucs, tact, picks = {}, {}, {}, {}
    for ts in (0, 1):
        ch = cvsel[ts].get("full_model_cell")
        for ins in (0, 1):
            S = sample[ins]
            sY, sv, so = S["Y"][:, :kp], S["valid"][:, :kp], S["own_pos"]
            if ch is None:
                pos, P = so.copy(), None
            else:
                pr = predict_ho(ts, ins, int(ch[0]))
                pos, P = _pos_from_scores(pr["S"], S["valid"], so, float(ch[1]), kp), pr.get("P")
            g = ST.eval_cell(sY, pos, so, S["logs"], ci)
            hot[(ts, ins)] = g
            picks[(ts, ins)] = pos
            aucs[(ts, ins)] = per_term_auc_top16_safe(P, sY, sv, kp)
            tact[(ts, ins)] = tactical_report(sY, pos, so)
    Ft = {ins: abs(hot[(0, ins)]["gain"] - hot[(1, ins)]["gain"]) for ins in (0, 1)}
    Fi = {ts: abs(hot[(ts, 0)]["gain"] - hot[(ts, 1)]["gain"]) for ts in (0, 1)}
    pv = {}
    for (ts, ins), pos in picks.items():
        S = sample[ins]
        a_ = np.arange(len(pos))
        d = 100.0 * (S["pdms149"][a_, S["idx"][a_, pos]] - S["pdms149"][a_, a_ho_pick[(ts, ins)]])
        b = ST.boot_mean(d, S["logs"], ci)
        pv[(ts, ins)] = {"delta": b["mean"], "lo": b["lo"], "hi": b["hi"]}
    ho = b_ho_bars({k: {"G": v["gain"], "lo": v["lo"]} for k, v in hot.items()}, Ft, Fi, {i: hot[(0, i)].get("guard_ok", True) for i in (0, 1)}, pv)
    out["B_HO"] = {"bars": ho, "F_train": Ft, "F_inf": Fi, "cells": {f"train{k[0]}_inf{k[1]}": {kk: vv for kk, vv in v.items()} for k, v in hot.items()}}
    out["tactical"] = {f"train{k[0]}_inf{k[1]}": {**v, "auc_top16": aucs[k]} for k, v in tact.items()}
    # ---- controls: INPUT ones + the array-derived ones
    c = dict(controls)
    c["C-ID"] = RA.c_id(Y16[..., 6], own, valid16)
    c["C-FORM"] = RA.c_form(bank["Y"], bank["valid"], own, kp, h_top, logs, ci)
    if red_cvsel is not None:
        c["C-RED"] = RA.c_red({"full_table": red_cvsel["table"], "full_bank_cell": red_cvsel.get("full_model_cell")})
    if untr_S0 is not None:
        c["C-UNTR"] = RA.c_untr(np.asarray(untr_S0)[:, :kp], valid16, Y16, own, logs, ci)
    out["controls"] = c
    out["outcome"] = draw_outcome_b(c, cv, ho)
    out["families"] = {"status": "see FAMILIES_B", "families": FAMILIES_B}
    out["_picks"] = {k: v for k, v in picks.items()}
    return out


def per_term_auc_top16_safe(P, Y16, valid16, kp):
    if P is None:
        return None
    return RA.per_term_auc_top16(np.asarray(P)[:, :kp], Y16, valid16)


# --------------------------------------------------------------------------------------------------------------------- main (loads, calls read_all)
def _load_cfg(rd: str, sd: int):
    import l7ns4b_train as TB
    rec = json.load(open(f"{rd}/run_record_b_s{sd}.json", encoding="utf-8"))
    if not rec.get("token"):
        raise SystemExit(f"REFUSED: run_record_b_s{sd} carries no gate token (a bypassed smoke run is never read)")
    return TB.BCfg.from_dict({k: (list(v) if isinstance(v, tuple) else v) for k, v in rec["cfg"].items()}), rec


def _read_ctrl_dirs(dirs: list) -> dict:
    out = {}
    for k, fname, key in (("C-MASK", "C_MASK.json", "pass"), ("C-FAN", "C_FAN.json", "pass_bit_exact")):
        recs, ok = [], bool(dirs)
        for d in dirs:
            f = os.path.join(d, fname)
            if not os.path.exists(f):
                recs.append({"dir": d, "missing": fname})
                ok = False
                continue
            r = json.load(open(f, encoding="utf-8"))
            recs.append({"dir": d, **r})
            ok &= bool(r.get(key))
        out[k] = {"pass": bool(ok), "datasets": recs}
    return out


def main(argv=None) -> int:
    import torch
    import copy
    import l7ns4_data as D
    import l7ns4b_cache as C
    import l7ns4b_scoredec as SD
    import l7ns4b_train as TB
    ap = argparse.ArgumentParser(prog="l7ns4b_read.py main", description=__doc__)
    for a_ in ("--run-dir", "--bank-fan", "--bank-q", "--bank-scores", "--bank-tokens", "--navsim-ci", "--sample-tokens", "--sample-scores-s0", "--sample-scores-s1", "--sample-fan-s0",
               "--sample-q-s0", "--sample-fan-s1", "--sample-q-s1", "--sample-cache-s0", "--sample-cache-s1", "--a1-ckpt", "--a-refit-dir", "--a-ho-picks-dir", "--control-json",
               "--fan-control-dirs", "--excluded-logs", "--out", "--py"):
        ap.add_argument(a_, required=True)
    ap.add_argument("--seal-sha256", required=True, help="sha256 of the SEALED card + Stage B amendment; refused if empty")
    a = ap.parse_args(argv)
    if len(a.seal_sha256) != 64 or any(ch not in "0123456789abcdef" for ch in a.seal_sha256):
        raise SystemExit("REFUSED: no sealed-card sha256")
    os.makedirs(a.out, exist_ok=True)
    R2, FH = D.kit()
    R2.R0._ensure_taniteval_importable(a.navsim_ci)
    ci = FH.load_navsim_ci(a.navsim_ci)
    rd = a.run_dir
    (cfg0, rec0), (cfg1, rec1) = _load_cfg(rd, 0), _load_cfg(rd, 1)
    r0 = {f: getattr(cfg0, f) for f in cfg0.__slots__ if f not in ("seed", "arms")}
    r1 = {f: getattr(cfg1, f) for f in cfg1.__slots__ if f not in ("seed", "arms")}
    if r0 != r1:
        raise SystemExit(f"REFUSED: the two seeds' recipes differ on {sorted(k for k in r0 if r0[k] != r1[k])}")
    hc = cfg0.head_cfg()
    ctl = json.load(open(a.control_json, encoding="utf-8"))
    if ctl.get("seal_sha256") != a.seal_sha256:
        raise SystemExit("REFUSED: control.json was written under another seal sha256")
    tdoc = json.load(open(a.bank_tokens, encoding="utf-8"))
    bank = RA._side(a.bank_fan, a.bank_q, a.bank_scores, tdoc, hc, "bank")
    logs = bank["logs"]
    fold = D.fold_of_logs([str(x) for x in tdoc["log_names"]], logs)
    D.assert_fold_disjoint(fold, logs)
    sdoc = json.load(open(a.sample_tokens, encoding="utf-8"))
    sample_logs = set(sdoc["token_log"].values())
    D.assert_logs_disjoint_from(logs, sample_logs, "the selection sample")
    excl = set(map(str, json.load(open(a.excluded_logs, encoding="utf-8"))))
    D.assert_logs_disjoint_from(logs, excl, "the 38 selection-scan logs and the 136 navtest logs")
    sides = {ins: RA._side(getattr(a, f"sample_fan_s{ins}"), getattr(a, f"sample_q_s{ins}"), getattr(a, f"sample_scores_s{ins}"), sdoc, hc, f"sample_s{ins}") for ins in (0, 1)}

    def pack(S):
        return dict(Y=S["Y"], valid=S["valid"], own_pos=S["own_pos"], logs=S["logs"], idx=S["idx"], pdms149=S["L"][..., 6], sel=S["sel"], tokens=S["tokens"])
    bank_p, sample_p = pack(bank), {i: pack(sides[i]) for i in (0, 1)}
    oof, cvsel, a_refit = {}, {}, {}
    for sd in (0, 1):
        z = np.load(f"{rd}/oof_b-sub_s{sd}.npz")
        oof[sd] = {int(k[len("S_step"):]): z[k] for k in z.files}
        cvsel[sd] = json.load(open(f"{rd}/cv_select_b-sub_s{sd}.json", encoding="utf-8"))
        a_refit[sd] = np.load(f"{a.a_refit_dir}/oof_nested_a-sub_s{sd}.npz")["pick"]
    red = json.load(open(f"{rd}/cv_select_b-red_s0.json", encoding="utf-8"))
    template = SD.ScoreDec.from_checkpoint(a.a1_ckpt, n_heads=cfg0.dec_heads)
    readers = {ins: C.CacheReader(getattr(a, f"sample_cache_s{ins}")) for ins in (0, 1)}
    for ins in (0, 1):
        if [str(t) for t in readers[ins].tokens] != [str(t) for t in sides[ins]["tokens"]]:
            raise SystemExit(f"REFUSED: sample cache s{ins} token order differs from the sample fan's")
        if not np.array_equal(readers[ins].get(np.arange(len(readers[ins])), ["idx32"])["idx32"].numpy(), sides[ins]["idx"][:, :cfg0.k_train]):
            raise SystemExit(f"REFUSED: sample cache s{ins} idx32 differs from the sample fan's top-{cfg0.k_train}")
    nx = readers[0].spec["X32"][0][-1]
    q_cols = TB.locate_q_cols(readers[0].get(np.arange(20), ["X32"])["X32"].numpy(), D.gather(np.asarray(sides[0]["side"]["q"])[:20], sides[0]["idx"][:20, :cfg0.k_train]))

    @torch.no_grad()
    def predict_ho(ts, ins, step):
        cfg = cfg0 if ts == 0 else cfg1
        md = TB.BModel(cfg, copy.deepcopy(template), np.zeros(nx), np.ones(nx), q_cols)
        md.load_state_dict(torch.load(f"{rd}/models/b-sub_s{ts}_m{cfg.n_folds}_st{step}.pt"))
        md.eval()
        P = np.concatenate([torch.sigmoid(md(readers[ins].get(np.arange(i, min(len(readers[ins]), i + 8))))).numpy() for i in range(0, len(readers[ins]), 8)])
        return {"S": H.scores_from_probs(cfg.head_cfg(), P), "P": P}
    a_ho = {}
    for ts in (0, 1):
        for ins in (0, 1):
            z = np.load(f"{a.a_ho_picks_dir}/picks_train{ts}_s{ins}.npz")
            m_ = dict(zip(map(str, z["token"]), z["pick_idx"]))
            sel_m = dict(zip(map(str, z["token"]), z["sel_idx"]))
            if any(str(t) not in m_ for t in sample_p[ins]["tokens"]) or any(int(sel_m[str(t)]) != int(s) for t, s in zip(sample_p[ins]["tokens"], sample_p[ins]["sel"])):
                raise SystemExit(f"REFUSED: A's held-out picks for train{ts}_s{ins} do not cover / agree with the sample tokens")
            a_ho[(ts, ins)] = np.asarray([m_[str(t)] for t in sample_p[ins]["tokens"]], np.int64)
    controls = dict(ctl)
    controls.pop("seal_sha256", None)
    controls.update(_read_ctrl_dirs([d for d in a.fan_control_dirs.split(",") if d]))
    controls["C-FOLD"] = {"pass": True, "logs_per_fold": [len({l for l, f in zip(logs, fold) if f == k}) for k in range(5)], "disjoint_from_sample": True, "disjoint_from_scan_and_navtest": True}
    ck_now = sha256_file(a.a1_ckpt)
    fr = [c_frozen(r["c_frozen"]["pinned_source_sha256_before"], r["c_frozen"]["after"], r["a1_ckpt_sha256"], ck_now) for r in (rec0, rec1)]
    controls["C-FROZEN"] = {"pass": bool(all(x["pass"] for x in fr) and rec0["a1_ckpt_sha256"] == rec1["a1_ckpt_sha256"]), "seeds": fr, "a1_ckpt_sha256_now": ck_now}
    z0 = np.load(f"{rd}/oof_b-sub_s0.npz")
    v = read_all(cfg=cfg0, bank=bank_p, oof=oof, cvsel=cvsel, a_refit_pick=a_refit, sample=sample_p, predict_ho=predict_ho, a_ho_pick=a_ho, controls=controls, ci=ci, red_cvsel=red,
                 untr_S0=z0["S_step0"])
    picks = v.pop("_picks")
    for (ts, ins), pos in picks.items():
        S = sides[ins]
        np.savez(f"{a.out}/picks_train{ts}_s{ins}.npz", token=np.asarray(S["tokens"]), pick_idx=S["idx"][np.arange(len(S["idx"])), pos], sel_idx=S["sel"])
    v["seal_sha256"], v["control_json_sha256"] = a.seal_sha256, sha256_file(a.control_json)
    v["families"] = {"status": "run" if v["outcome"]["outcome"] != "INVALID" else "NOT RUN (INVALID)", "families": FAMILIES_B,
                     "paired_tool": RA.run_families(a.out, a.out + "/families", a.py) if v["outcome"]["outcome"] != "INVALID" else None}
    json.dump(v, open(f"{a.out}/L7NS4B_VERDICT.json", "w"), indent=1, default=str)
    print("ZZL7NS4B_VERDICT", v["outcome"]["outcome"], flush=True)
    return 0


def make_control_main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="l7ns4b_read.py make-control", description="Write control.json (C-REACH, C-LEAKIN, C-PASS, C-STEP0) from the gate evidence, the code tree and the step-0 fixture.")
    for a_ in ("--gate-dir", "--out", "--a1-ckpt", "--step0-fixtures", "--bank-fan", "--bank-q", "--metric-cache-dir"):
        ap.add_argument(a_, required=True)
    ap.add_argument("--seal-sha256", required=True)
    ap.add_argument("--dec-heads", default="8")
    ap.add_argument("--live-pass", action="store_true")
    a = ap.parse_args(argv)
    import torch
    import l7ns4_data as D
    import l7ns4b_cache as C
    import l7ns4b_scoredec as SD
    template = SD.ScoreDec.from_checkpoint(a.a1_ckpt, n_heads=int(a.dec_heads))
    fx = [C.CacheReader(d) for d in a.step0_fixtures.split(",") if d]

    class Cat:                                                                       # the concatenation of the fixture dirs (the card: 200 bank tokens, both seeds)
        def get(self, ix, fields=None):
            ix = np.asarray(ix)
            n = [len(r) for r in fx]
            outs = []
            for j, r in enumerate(fx):
                lo_ = sum(n[:j])
                sel = ix[(ix >= lo_) & (ix < lo_ + n[j])] - lo_
                if len(sel):
                    outs.append(r.get(sel, fields))
            return {k: torch.cat([o[k] for o in outs]) for k in outs[0]}
    n0 = sum(len(r) for r in fx)

    def build():
        fan = {k: v for k, v in np.load(a.bank_fan).items()}
        q = np.load(a.bank_q)
        q = q["q"] if "q" in q.files else q[q.files[0]]
        keep = D.e9_survivors({k: v[:50] for k, v in fan.items() if k not in ("arm", "n_candidates")})
        idx, _ = D.topk_indices(np.asarray(fan["sel_score_v3"][:50], np.float64), keep, 32)
        return D.build_features_topk({k: v[:50] for k, v in fan.items() if k not in ("arm", "n_candidates")}, q[:50], idx)
    ctl = make_control(a.gate_dir, os.path.dirname(os.path.abspath(__file__)), a.out, a.seal_sha256, step0=(template, Cat(), n0), builder=build, forbidden_dir=a.metric_cache_dir,
                       live_pass=a.live_pass)
    print("ZZL7NS4B_CONTROL " + json.dumps({k: (v.get("pass") if isinstance(v, dict) else v) for k, v in ctl.items()}))
    return 0


if __name__ == "__main__":
    _cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if _cmd == "main":
        sys.exit(main(sys.argv[2:]))
    if _cmd == "make-control":
        sys.exit(make_control_main(sys.argv[2:]))
    raise SystemExit("usage: l7ns4b_read.py main|make-control ...  (all flags required; refuses without the seal sha256)")
