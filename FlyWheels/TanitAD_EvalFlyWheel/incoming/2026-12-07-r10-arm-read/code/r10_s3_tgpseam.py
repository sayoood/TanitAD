#!/usr/bin/env python3
"""r10_s3_tgpseam -- the OPT-IN TGP export of the S3 navtest read (WP15 ``R10S3-TGPSEAM``; D-S3-FAMINPUT-1; MM answers of 2026-12-10, s3fam README "MM answers" 1).

THE GAP.  s3fam's TACTICAL goal-setting cell (``tgp_err_m``, a deciding S3 cell) reads the seam field ``tgp_xy`` [N, 2] (+ optional ``tgp_valid`` [N]) = the TGP's 4.0 s point in the t0 ego frame, metres
(``2026-12-11-s3fam/code/s3fam.py:18-22, :45``; ``s3_premises.py:52`` ``TGP_SEAM``).  The seams are written by ``run_bridge8.write_seam`` (``np.savez``, ``run_bridge8.py:43-73``) and carried no TGP
field, so the cell read UNAVAILABLE on every S3 read.  The model DOES compute it: ``RefCV3Model._r10_scene_feeds`` caches ``r10_tgp_mu`` (``refc_v3.py:2545``) and ``forward`` returns the cache
(``out.update(cache)``, ``refc_v3.py:3207``).

WHY A NEW FILE (and not an edit of ``run_bridge8.py`` / ``refcv8_bridge.py``).  Both are byte-pinned: ``s3_premises.BRIDGE_PINS`` (``s3_premises.py:33-37``) refuses a read whose bridge differs, and the sealed
A1 / A1X-C / S2 reads run those exact bytes (pin census: the MM hand-back of WP15; `2026-10-19-refcv8-navsim/MANIFEST.sha256` lines 3-4 and `s3_premises.py:34-35` name their bytes).  So the export is a WRAPPER, in the style of ``r8ns_bridge_wrap.py`` (which calls ``run_bridge8.main`` unchanged): it
patches TWO module attributes of the imported bridge for the duration of the process, calls the ORIGINAL functions, and adds data around them.
  * ``refcv8_bridge.run_model8`` -- the original runs; a forward hook on the model captures ``out["r10_tgp_mu"]`` of that ONE forward and the value is returned inside ``res["diag"]["r10_tgp_mu"]``.
    ``diag`` is written verbatim into the row (``run_bridge8.py:233``), so the value rides the RESUMABLE ``rows_<arm>.jsonl`` and survives a restart.
  * ``run_bridge8.write_seam`` -- the original writes the seam and the manifest; then, only if the rows carry the TGP, the npz is re-saved with ``tgp_xy`` / ``tgp_valid`` appended and the manifest gains
    a ``tgp_export`` block.
OFF IS BYTE-IDENTICAL.  A model without ``model.r10_tgp`` (any S2 / A1X-C checkpoint) never gets a hook, no ``diag`` key and no seam key: the original functions' outputs are returned untouched.  And the
wrapper is only reached when the S3 launcher asks for it (``pod/r10_navtest_read.sh`` under ``R10_S3``); every S2 path keeps its exact bytes.

FRAME AND UNITS (established from source, never assumed):
  * ``TacticalGoalPoint.forward`` returns ``mu = o[:, :2] * GOAL_OUT_SCALE_M`` (``refcv10_tgp.py:153``; "the head's raw output is multiplied by this -> metres", ``:71``): METRES.
  * its target is ``traj_tgt[:, head.slot, :2]`` (``refcv10_tgp.py:295-301``) with ``head.slot`` = the ``V3_HORIZONS`` slot of t_g = 4.0 s (``slot_for``, ``:78``), i.e. the SAME space as the plan
    ``out["traj"]`` knots (the plan's knot at 4.0 s is slot 5 of 0.5, 1, 1.5, 2, 3, 4, 5, 6 s -- ``refcv8_bridge.py:44``): the t0 EGO frame, x forward / y left.
  * the bridge hands those knots to NavSim with NO axis permutation and NO scaling (``knots_to_navsim``: "both systems are x-forward / y-left / CCW-positive", ``taniteval/bench/navsim/bridge.py:296-309``),
    and the spline passes through a knot at its knot time, so NavSim pose 7 (4.0 s) IS knot 5.  s3fam compares ``tgp_xy`` with ``human_future_poses[7, :2]`` (``s3fam.py:20``).
  => the conversion is the IDENTITY (``mu_to_seam``): float32 [B, 2] -> [2] metres.  It is a named function so that a frame / unit error is a one-line, testable regression.
"""
from __future__ import annotations

import json
import os
import runpy
import sys

SCHEMA = "r10_s3_tgpseam-1"
SEAM_FIELD, VALID_FIELD = "tgp_xy", "tgp_valid"     # s3_premises.TGP_SEAM["field"] / ["valid_field"]
MODEL_KEY = "r10_tgp_mu"                            # the forward output key (refc_v3.py:2545)
DIAG_KEY = "r10_tgp_mu"                             # where the row carries it: row["diag"][DIAG_KEY] = [x, y] metres
T_G_S, PLAN_SLOT = 4.0, 5                           # s3_premises.TGP_SEAM["t_g_s"] / ["plan_slot"]
_MODEL_SOURCES = ("refcv8", "prior_model_free")     # run_bridge8._MODEL_SOURCES


class TgpSeamRefused(RuntimeError):
    pass


def mu_to_seam(mu):
    """[1, 2] ``r10_tgp_mu`` (metres, t0 ego frame, x fwd / y left) -> [2] float list, the seam's convention (see the module docstring: the IDENTITY)."""
    import numpy as np
    a = np.asarray(mu, dtype=np.float32)
    if a.shape != (1, 2):
        raise TgpSeamRefused(f"r10_tgp_mu has shape {list(a.shape)}, not [1, 2]")
    xy = a[0].astype(np.float64)  # EXPORT-CONVERT
    return [float(xy[0]), float(xy[1])]


def _check_head(model) -> None:
    head = getattr(model, "r10_tgp", None)
    t_g = float(getattr(head, "t_g", float("nan")))
    slot = int(getattr(head, "slot", -1))
    if abs(t_g - T_G_S) > 1e-9 or slot != PLAN_SLOT:
        raise TgpSeamRefused(f"the built TGP is t_g {t_g} s / slot {slot}, not the {T_G_S} s / slot {PLAN_SLOT} head s3fam reads (s3_premises.TGP_SEAM)")


def install(RB8, export: bool = True) -> dict:
    """Patch ``RB8.B.run_model8`` and ``RB8.write_seam`` (``RB8`` = the imported ``run_bridge8``).  Returns the originals."""
    import numpy as np
    B = RB8.B
    orig = {"run_model8": B.run_model8, "write_seam": RB8.write_seam}
    if not export:
        return orig

    def run_model8_x(model, *a, **k):
        if getattr(model, "r10_tgp", None) is None:                # OFF: a checkpoint without the head -> the original, untouched
            return orig["run_model8"](model, *a, **k)
        _check_head(model)
        store: dict = {}

        def hook(_m, _i, out):
            if isinstance(out, dict) and MODEL_KEY in out:
                store["mu"] = out[MODEL_KEY].detach().float().cpu().numpy()

        h = model.register_forward_hook(hook)
        try:
            res = orig["run_model8"](model, *a, **k)
        finally:
            h.remove()
        if "mu" not in store:
            raise TgpSeamRefused("the TGP head is built but the forward returned no `r10_tgp_mu`: nothing to export (the scene hook did not call it)")
        res = dict(res)
        diag = dict(res.get("diag") or {})
        diag[DIAG_KEY] = mu_to_seam(store["mu"])  # EXPORT-LINE
        res["diag"] = diag
        return res

    def write_seam_x(out_dir, arm, order, recs, toks, man):
        m = orig["write_seam"](out_dir, arm, order, recs, toks, man)
        if not m.get("n_rows"):
            return m
        tok_l = [t for t in order if t in recs]
        rows = [recs[t] for t in tok_l]
        is_model = [r.get("source") in _MODEL_SOURCES for r in rows]
        diags = [(r.get("diag") or {}) if im else {} for r, im in zip(rows, is_model)]
        if not any(DIAG_KEY in d for d in diags):
            return m                                                 # OFF: the seam and manifest stay exactly as the original wrote them
        xy = np.full((len(rows), 2), np.nan, np.float32)
        for i, d in enumerate(diags):
            if DIAG_KEY in d:
                xy[i] = np.asarray(d[DIAG_KEY], np.float64)
        valid = np.isfinite(xy).all(axis=1)
        path = os.path.join(out_dir, f"seam_{arm}.npz")
        with np.load(path, allow_pickle=False) as z:
            keep = {k: z[k] for k in z.files}
        if list(keep["token"]) != tok_l:
            raise TgpSeamRefused("the seam's token order differs from the rows' order: refusing to attach tgp_xy")
        keep[SEAM_FIELD], keep[VALID_FIELD] = xy, valid
        np.savez(path, **keep)
        n_model = int(sum(is_model))
        m = dict(m)
        m["tgp_export"] = {"schema": SCHEMA, "field": SEAM_FIELD, "valid_field": VALID_FIELD, "n_rows": len(rows), "n_valid": int(valid.sum()), "n_model_rows": n_model,
                           "n_model_rows_without_tgp": int(sum(1 for im, d in zip(is_model, diags) if im and DIAG_KEY not in d)),
                           "source": "RefCV3Model forward out['r10_tgp_mu'] (refc_v3.py:2545, :3207), the model's own prediction (not the fed goal)",
                           "frame": "t0 ego frame, x forward / y left", "units": "metres", "t_g_s": T_G_S, "plan_slot": PLAN_SLOT, "conversion": "identity (mu_to_seam)"}
        B.json_dump(m, os.path.join(out_dir, f"seam_{arm}.manifest.json"))
        return m

    B.run_model8, RB8.write_seam = run_model8_x, write_seam_x
    return orig


def check_reach(seam_npz: str, n: int | None = None) -> list:
    """The artifact assertion for a seam written through the wrapper: -> reasons ([] = the TGP is exported and well-formed)."""
    import numpy as np
    reasons = []
    with np.load(seam_npz, allow_pickle=False) as z:
        keys = set(z.files)
        if SEAM_FIELD not in keys:
            return [f"seam has no `{SEAM_FIELD}`"]
        a = np.asarray(z[SEAM_FIELD])
        v = np.asarray(z[VALID_FIELD]) if VALID_FIELD in keys else None
        ntok = len(z["token"])
    if a.ndim != 2 or a.shape != (ntok if n is None else n, 2):
        reasons.append(f"`{SEAM_FIELD}` has shape {list(a.shape)} for {ntok if n is None else n} tokens")
    if v is None or v.shape != (a.shape[0],) or v.dtype != bool:
        reasons.append(f"`{VALID_FIELD}` missing / not a bool [N]")
    elif not v.any():
        reasons.append("no valid TGP row")
    elif not np.isfinite(a[v]).all():
        reasons.append("a row marked valid is non-finite")
    return reasons


def main(argv=None) -> int:
    """``python r10_s3_tgpseam.py <r8ns_bridge_wrap.py> <pkg_code_dir> -- <run_bridge8 argv ...>``: patch, then run ``r8ns_bridge_wrap.py`` UNCHANGED in this process (it imports the patched run_bridge8)."""
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "--check":                    # the launcher's artifact assertion: --check <bridge_navtest dir> [n_expected]
        d, n = argv[1], (int(argv[2]) if len(argv) > 2 else None)
        bad = {}
        for arm in ("R8_LEGAL", "R8_LEGAL_s1"):
            r = check_reach(os.path.join(d, f"seam_{arm}.npz"), n)
            if r:
                bad[arm] = r
        print("QQTGP", json.dumps(bad))
        return 1 if bad else 0
    if len(argv) < 4 or argv[2] != "--":
        sys.exit("usage: r10_s3_tgpseam.py <r8ns_bridge_wrap.py> <pkg_code_dir> -- <run_bridge8 argv ...>")
    wrap, code, rest = argv[0], argv[1], argv[3:]
    sys.path.insert(0, code)
    import run_bridge8 as RB8
    install(RB8)
    out = rest[rest.index("--out") + 1] if "--out" in rest else "."
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "tgp_export_record.json"), "w", encoding="utf-8") as fh:
        json.dump({"schema": SCHEMA, "wrapped": wrap, "pkg_code": code, "field": SEAM_FIELD}, fh, indent=1)
    sys.argv = [wrap, code, "--"] + rest
    runpy.run_path(wrap, run_name="__main__")
    return 0


if __name__ == "__main__":
    sys.exit(main())
