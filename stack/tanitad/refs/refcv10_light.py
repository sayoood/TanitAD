"""refcv10 P7(d) / R10-LIGHT -- red-light LABELS for the TL_RED tactical goal head on the NAVSIM line. Labels only: no new model input, no new parameter.

Why this exists (P7_FINDINGS_AND_SPEC.md findings 3-4, MEASURED at mirror tip ee797111)
--------------------------------------------------------------------------------------
refcv10 = A1X-C (`refc_v3_train.py --tac-decoder-v6`). Its TRAFFIC_LIGHT_REACT_RED goal query exists, but on the NAVSIM line it is UNTRAINED: `nt_labels.py`
builds the v9 release with `rec = None` (no Alpamayo CoT on NAVSIM), so the release carries 0 rows with a TL weight bit. OpenScene keeps `(lane_connector_id,
is_red)` per frame and `cap_geom._light_slice` already turns that into "a red light on the ego route within 40 m ahead". This module is the trainer side of the
label store `scripts/build_r10_light_labels.py` writes from it.

What it changes (and the ONE thing)
-----------------------------------
With `--r10-light-labels <npz> --r10-light-labels-md5 <hex>` the trainer OVERRIDES index 17 (`TRAFFIC_LIGHT_REACT_RED` in `TACTICAL_GOAL_TOKENS_V7`) of the
window's `tac_goal_y` / `tac_goal_w` from the store, keyed by clip id (= the NAVSIM token, through the token table). RED ONLY: NAVSIM has no yellow state, so
YELLOW / GREEN / the colourless token stay unsupervised. Nothing else moves: the other 21 cells are the release's own bits, bit for bit.

THE DEAD-OVERRIDE TRAP THIS MODULE ALSO CLOSES (CLAUDE.md "built, tested, unreachable"; found by reading the trainer, not by a test)
-----------------------------------------------------------------------------------------------------------------------------------
Overriding the per-window TARGET is not enough. The trainer derives the goal `pos_weight` and the goal CLASS MASK from the v9 release's own census
(`refcv8_train.v9_goal_census` -> `tac_goal_head.mask_report`), and `mask_report` switches OFF every class with `pos == 0` (refc_v3_train.py, the v9 census
block). On the NAVSIM release TL_RED has pos 0, so the class mask would be 0 and the pos_weight 0.0: the loss multiplies the override by 0 and the head
learns NOTHING, while the batch dumps show a perfect TL_RED target. `patch_census` therefore rewrites the TL_RED census entry from the SAME join the override
uses, BEFORE the mask is derived, and `dvb_check` reads the resulting mask / pos_weight back off the built model (a masked-out head is a G-DVB mismatch).

Admissibility (PI rulings 2026-08-03, both)
-------------------------------------------
* LABELS MAY USE EGO (map, route, future); INFERENCE IS VISION-ONLY. The store is read in `V3Dataset.__getitem__` as a TARGET and nowhere else: no forward,
  no model input, no goal input. The map and the OpenScene annotations are privileged, at label time only.
* A GOAL INPUT MUST NOT CARRY THE SITUATION CLASSIFIER. This adds no goal input at all; the TL_RED logit still reaches nothing downstream (the TL -> lon edge
  is the PI's open decision D1 and is NOT built here).

REACHABILITY, one hop per line, each pinned in tests/test_r10_light_labels.py
  argv `--r10-light-labels` / `--r10-light-labels-md5` (default off / None; BOTH named in the arm's argv, mutually required)
  -> `pin_args` (both directions) -> `attach_dataset(ds, args, sid2clip)` (train(), at the v9 census, BEFORE `mask_report`: `ds._r10_light`, a join of EVERY window)
  -> `patch_census` (TL_RED's pos / neg from the join) -> `mask_report` -> `model._tac_goal_class_mask[17] == 1`, `model._tac_goal_pos_weight[17] > 0`
  -> `attach_model` (`model._r10_light`, read by G-DVB) -> V3Dataset.__getitem__ -> `override_goal` -> `item["tac_goal_y"/"tac_goal_w"]`
  -> default collate -> `compute_losses_v3` -> `tactical_behaviour_losses(goal_y, goal_w, goal_class_mask)` -> `tac_goal_loss` -> `.backward()`
  -> telemetry `r10_light_n_pos` / `r10_light_n_sup` / `r10_light_bce` in the log row (G-LIVE reads them).
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import zipfile

import numpy as np

from tanitad.models import vocab_v7

GOAL_TOKEN = "TRAFFIC_LIGHT_REACT_RED"
#: index of the token in the frozen 22-token vocabulary; derived from SOURCE, and pinned equal to the trainer's `v7l.TAC_GOAL_TOKENS` and `v9_labels.GOAL22`
#: by the test module (a derived constant that silently changes the experiment when its input changes)
GOAL_IDX = vocab_v7.TACTICAL_GOAL_TOKENS_V7.index(GOAL_TOKEN)

FLAG, DEST = "--r10-light-labels", "r10_light_labels"
MD5_FLAG, MD5_DEST = "--r10-light-labels-md5", "r10_light_labels_md5"
SCHEMA = "tanitad.r10_light_labels/1"
#: a launch whose store covers fewer than this fraction of the run's windows is REFUSED (a masked window is a counted, silent subset)
MIN_COVERAGE = 0.999
#: the v9 release row of the window NOW on the NAVSIM line (`nt_labels.py`: "ONE row per token at k = 9"); recorded in the store, checked against every window
DEFAULT_NOW_ROW = 9
ARRAYS = ("token", "clip_id", "y", "w", "meta")


# ------------------------------------------------------------------------------------------------------------------ #
# the store: a DETERMINISTIC npz (fixed zip timestamps, sorted rows) so its md5 is reproducible                        #
# ------------------------------------------------------------------------------------------------------------------ #
def file_md5(path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for blk in iter(lambda: fh.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def write_store(path, tokens, clip_ids, y, w, meta: dict) -> dict:
    """Write the store and return ``{"path", "md5", "n_tokens", "n_pos", "n_labelled"}``. Rows are sorted by token and the zip carries a FIXED timestamp, so the
    same inputs give the same bytes (``np.savez`` stamps the wall clock into every member: its md5 is not reproducible)."""
    tokens, clip_ids = [str(t) for t in tokens], [str(c) for c in clip_ids]
    y, w = np.asarray(y, np.uint8), np.asarray(w, np.uint8)
    if not (len(tokens) == len(clip_ids) == len(y) == len(w)):
        raise SystemExit("[r10-light] write_store: token / clip_id / y / w lengths disagree")
    if len(set(tokens)) != len(tokens) or len(set(clip_ids)) != len(clip_ids):
        raise SystemExit("[r10-light] write_store: a token or a clip id appears twice")
    if ((y > 1) | (w > 1)).any() or (y.astype(bool) & ~w.astype(bool)).any():
        raise SystemExit("[r10-light] write_store: y and w must be 0/1 and a positive must carry w = 1")
    order = np.argsort(np.asarray(tokens))
    n_pos, n_lab = int((y & w).sum()), int(w.sum())
    meta = dict(meta, schema=SCHEMA, goal_token=GOAL_TOKEN, goal_idx=GOAL_IDX, n_tokens=len(tokens), n_pos=n_pos, n_labelled=n_lab)
    arrs = {"token": np.asarray(tokens)[order], "clip_id": np.asarray(clip_ids)[order], "y": y[order], "w": w[order],
            "meta": np.asarray(json.dumps(meta, sort_keys=True))}
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as zf:
        for name in ARRAYS:
            buf = io.BytesIO()
            np.lib.format.write_array(buf, arrs[name], allow_pickle=False)
            zi = zipfile.ZipInfo(name + ".npy", date_time=(1980, 1, 1, 0, 0, 0))
            zi.compress_type, zi.external_attr = zipfile.ZIP_STORED, 0o644 << 16
            zf.writestr(zi, buf.getvalue())
    return {"path": str(path), "md5": file_md5(path), "n_tokens": len(tokens), "n_pos": n_pos, "n_labelled": n_lab}


class LightStore:
    """The label store, md5-bound. Read-only, picklable, fork-safe. REFUSES a different file (md5), an empty positive set (n_pos == 0: the head would learn
    "never red") and a malformed one."""

    def __init__(self, path, expect_md5):
        self.path = str(path)
        if not expect_md5:
            raise SystemExit(f"[r10-light] {MD5_FLAG} is not set: the launch must bind the exact label file")
        self.md5 = file_md5(self.path)
        if self.md5 != str(expect_md5).strip().lower():
            raise SystemExit(f"[r10-light] ⛔ md5 mismatch: {self.path} is {self.md5}, the launch binds {expect_md5}: a different file is a different experiment")
        z = np.load(self.path, allow_pickle=False)
        miss = [k for k in ARRAYS if k not in z.files]
        if miss:
            raise SystemExit(f"[r10-light] {self.path} is not a {SCHEMA} store: missing {miss}")
        self.meta = json.loads(str(z["meta"]))
        if self.meta.get("schema") != SCHEMA or int(self.meta.get("goal_idx", -1)) != GOAL_IDX:
            raise SystemExit(f"[r10-light] {self.path}: schema {self.meta.get('schema')!r} / goal_idx {self.meta.get('goal_idx')!r} is not {SCHEMA!r} / {GOAL_IDX}")
        self.tokens, self.clip_ids = [str(t) for t in z["token"]], [str(c) for c in z["clip_id"]]
        self.y, self.w = np.asarray(z["y"], np.uint8), np.asarray(z["w"], np.uint8)
        if len(set(self.clip_ids)) != len(self.clip_ids):
            raise SystemExit(f"[r10-light] {self.path}: a clip id appears twice")
        self.n_pos = int((self.y & self.w).sum())
        if self.n_pos == 0:
            raise SystemExit(f"[r10-light] ⛔ {self.path} has n_pos == 0: no red-light positive, TL_RED would be trained on negatives only (and masked off by the "
                             f"goal census) -- the lever would reach nothing")
        self.now_row = int(self.meta.get("now_row", DEFAULT_NOW_ROW))
        self._ix = {c: i for i, c in enumerate(self.clip_ids)}

    def get(self, clip_id):
        i = self._ix.get(str(clip_id))
        return None if i is None else (int(self.y[i]), int(self.w[i]))

    def has(self, clip_id) -> bool:
        return str(clip_id) in self._ix


class LightSource:
    """What `V3Dataset.__getitem__` needs: the store and the sid -> clip table (the v2 manifest's)."""

    def __init__(self, store: LightStore, sid2clip: dict):
        self.store, self.sid2clip = store, dict(sid2clip)


# ------------------------------------------------------------------------------------------------------------------ #
# argv contract                                                                                                       #
# ------------------------------------------------------------------------------------------------------------------ #
def is_on(args) -> bool:
    return bool(getattr(args, DEST, None))


def add_arguments(g) -> None:
    g.add_argument(FLAG, dest=DEST, type=str, default=None,
                   help="R10-LIGHT: the red-light label store (`tanitad.r10_light_labels/1` npz built by scripts/build_r10_light_labels.py): overrides goal index 17 "
                        "(TRAFFIC_LIGHT_REACT_RED) of tac_goal_y / tac_goal_w for every window. Labels only. Needs --tac-decoder-v6, --w-tac-v6 > 0 and the v9 "
                        "release (--refcv8 --r8-v9-labels). Mutually required with --r10-light-labels-md5; default off")
    g.add_argument(MD5_FLAG, dest=MD5_DEST, type=str, default=None,
                   help="R10-LIGHT: the label store's md5 (the launch binds the exact labels; mutually required with --r10-light-labels)")


def pin_args(args) -> None:
    """The lever's refusals, BOTH directions. OFF with no orphan flag: a no-op."""
    labels, md5 = getattr(args, DEST, None), getattr(args, MD5_DEST, None)
    if not labels and not md5:
        return
    bad = []
    if not labels:
        bad.append(f"{MD5_FLAG} without {FLAG}: it would reach nothing (a dead flag)")
    if not md5:
        bad.append(f"{FLAG} without {MD5_FLAG}: the launch must bind the exact label file (the two flags are mutually required)")
    elif len(str(md5).strip()) != 32 or any(ch not in "0123456789abcdefABCDEF" for ch in str(md5).strip()):
        bad.append(f"{MD5_FLAG} {md5!r} is not a 32-hex md5")
    if labels:
        if not getattr(args, "tac_decoder_v6", False):
            bad.append("--tac-decoder-v6 is not set: the TL_RED goal query this overrides exists only in the v6 behaviour decoder (the label would reach nothing)")
        if not float(getattr(args, "w_tac_v6", 0.0) or 0.0) > 0.0:
            bad.append("--w-tac-v6 is not > 0: the goal BCE the label feeds is not in the loss (name a positive weight in the argv)")
        if not (getattr(args, "refcv8", False) and getattr(args, "r8_v9_labels", None)):
            bad.append("--refcv8 with --r8-v9-labels is not set: the override sits on the v9 goal targets (`r8_v9_targets`) and the census that derives the class mask")
        if not getattr(args, "v2_cache", None):
            bad.append("--v2-cache is not set: the labels join on the run's clips")
    if bad:
        raise SystemExit(f"[r10-light] {FLAG} refused:\n  - " + "\n  - ".join(bad))


# ------------------------------------------------------------------------------------------------------------------ #
# the dataset side                                                                                                    #
# ------------------------------------------------------------------------------------------------------------------ #
def attach_dataset(ds, args, sid2clip: dict) -> dict:
    """Train-time wiring (`train()`, at the v9 census, BEFORE `mask_report`). OFF: touches nothing, returns `{}`. Loads the store (md5 bound; n_pos == 0 refused),
    joins EVERY window through the store's own lookup at k = t + w - 1 + raw_offset, REFUSES a store whose `now_row` is not that k and a coverage below
    `MIN_COVERAGE`. Sets `ds._r10_light` and returns the census the trainer stamps (`pos` / `neg` / `ignored` over the windows)."""
    if not is_on(args):
        return {}
    store = LightStore(getattr(args, DEST), getattr(args, MD5_DEST))
    src = LightSource(store, sid2clip)
    w = int(ds.window)
    n = hit = bad_row = no_clip = pos = neg = 0
    for e_i, t in ds.index:
        ep = ds.episodes[e_i]
        k = int(t) + w - 1 + int(ds._raw_offset(ep))
        n += 1
        if k != store.now_row:
            bad_row += 1
            continue
        cid = src.sid2clip.get(int(ep.episode_id))
        rec = None if cid is None else store.get(cid)
        if cid is None:
            no_clip += 1
        elif rec is not None:
            hit += 1
            if rec[1]:
                pos += rec[0]
                neg += 1 - rec[0]
    if bad_row:
        raise SystemExit(f"[r10-light] ⛔ {bad_row} of {n} windows are not at the label's instant (v9 row {store.now_row}): the labels are the state at a NAVSIM "
                         f"token's t0; run with --window-starts first so every token-episode contributes exactly its t0 window")
    frac = hit / max(n, 1)
    if frac < MIN_COVERAGE:
        raise SystemExit(f"[r10-light] ⛔ the label store covers {hit} of {n} windows ({frac:.4f} < {MIN_COVERAGE}; {no_clip} windows have no clip in the manifest): "
                         f"TL_RED would train on a masked subset. Rebuild the labels for every train token")
    ds._r10_light = src
    return {"path": store.path, "md5": store.md5, "n_windows": n, "n_labelled": hit, "frac": frac, "pos": pos, "neg": neg,
            "n_store_pos": store.n_pos, "now_row": store.now_row, "source": store.meta.get("source"), "builder": store.meta.get("builder")}


def override_goal(src: LightSource, sid: int, y, w, excluded: bool = False):
    """The window's `tac_goal_y` / `tac_goal_w` ([22] float32) with index 17 REPLACED from the store. Returns NEW tensors (the release's arrays are never
    written through). A G3-excluded clip keeps weight 0 (the trainer's own `* (0.0 if _x8 else 1.0)`). A window with no record is returned unchanged."""
    cid = src.sid2clip.get(int(sid))
    rec = None if cid is None else src.store.get(cid)
    y, w = y.clone(), w.clone()
    if rec is None:
        return y, w
    y[GOAL_IDX] = float(rec[0])
    w[GOAL_IDX] = float(rec[1]) * (0.0 if excluded else 1.0)
    return y, w


def patch_census(census: dict, stats: dict) -> dict:
    """The goal census (`refcv8_train.v9_goal_census`'s dict) with TL_RED's entry REPLACED by the join's counts -- the entry `mask_report` and
    `v9_goal_pos_weight` read. Without this the class mask is 0 on the NAVSIM release (pos 0) and the override trains nothing (module docstring). OFF: unchanged."""
    if not stats:
        return census
    n = max(int(stats["n_windows"]), 1)
    pos, neg = int(stats["pos"]), int(stats["neg"])
    out = dict(census)
    out[GOAL_TOKEN] = {"pos": pos, "neg": neg, "ignored": int(stats["n_windows"]) - pos - neg, "prevalence": pos / n, "provenance": ["r10-light-labels"],
                       "supervised_negative": neg > 0, "negatives_policy": "r10-light-labels", "entailed_false_by": []}
    return out


def attach_model(model, args, stats: dict) -> None:
    """After the class mask / pos_weight are on the model: `model._r10_light` (what G-DVB and the stamp read). OFF: nothing."""
    if not is_on(args):
        return
    mask = getattr(model, "_tac_goal_class_mask", None)
    pw = getattr(model, "_tac_goal_pos_weight", None)
    model._r10_light = {"schema": SCHEMA, "md5": stats["md5"], "n_pos": int(stats["pos"]), "n_neg": int(stats["neg"]),
                        "class_mask": None if mask is None else float(mask[GOAL_IDX]), "pos_weight": None if pw is None else float(pw[GOAL_IDX])}


def attach_model_from_stamp(model, args, config: dict) -> None:
    """The EVAL loader's twin of `attach_model` (`refcv7_loader`, before G-DVB): the same `model._r10_light`, read from the run's config.json stamp + the class mask /
    pos_weight the loader itself derived from the STAMPED census (`tac_goal_stats`). No labels are read at eval. OFF: nothing. A launch that declared the lever
    but whose config carries no stamp is REFUSED (the eval build would not be the train build: G-EVAL)."""
    if not is_on(args):
        return
    st = (config or {}).get("r10_light_labels")
    if not st:
        raise SystemExit("[r10-light] the argv declares --r10-light-labels but config.json carries no `r10_light_labels` stamp: the eval build cannot reproduce the train build")
    attach_model(model, args, {"md5": st["md5"], "pos": st["n_pos"], "neg": st["n_neg"]})


def stamp(model, args) -> dict | None:
    """config.json[r10_light_labels]: what the launch declares AND what was built. None when OFF (a default config is unchanged)."""
    built = getattr(model, "_r10_light", None)
    if built is None:
        return None
    return dict(built, declared={"labels": getattr(args, DEST, None), "md5": getattr(args, MD5_DEST, None)}, goal_token=GOAL_TOKEN, goal_idx=GOAL_IDX,
                scope="RED only; targets only; no model input, no new parameter")


def telemetry(goal_y, goal_w, class_mask, logits=None) -> dict:
    """The TL_RED cell's own log numbers (G-LIVE reads them): n_pos, n_sup (after the class mask, exactly as the loss sees it) and, when logits are given, the
    TL_RED-only BCE (no_grad, un-weighted). Floats, always present when the lever is on: an all-negative batch reads n_pos 0.0, never a missing key."""
    import torch
    import torch.nn.functional as F
    with torch.no_grad():
        yv, wv = goal_y[:, GOAL_IDX].float(), goal_w[:, GOAL_IDX].float()
        if class_mask is not None:
            wv = wv * float(torch.as_tensor(class_mask)[GOAL_IDX])
        out = {"r10_light_n_pos": float(((yv > 0.5) & (wv > 0)).sum()), "r10_light_n_sup": float((wv > 0).sum())}
        if logits is not None:
            per = F.binary_cross_entropy_with_logits(logits[:, GOAL_IDX].float(), yv, reduction="none")
            out["r10_light_bce"] = float((per * wv).sum() / wv.sum().clamp_min(1.0))
        return out


# ------------------------------------------------------------------------------------------------------------------ #
# G-DVB                                                                                                                #
# ------------------------------------------------------------------------------------------------------------------ #
def dvb_check(model, args) -> list:
    """`built` lever: declared <=> `model._r10_light` exists, AND the TL_RED class is TRAINABLE on the built model (class mask 1, pos_weight > 0, n_pos > 0) and
    the build's md5 is the argv's. A declared lever whose class the census masked off is the dead-override defect."""
    from tanitad.train.declared_vs_built import Mismatch
    declared, built = is_on(args), getattr(model, "_r10_light", None)
    out = []
    if declared != (built is not None):
        out.append(Mismatch(DEST, declared, built is not None, "model._r10_light", "argv and the build disagree"))
    if built is not None and declared:
        for what, want, got in (("class_mask[TL_RED]", 1.0, built.get("class_mask")), ("n_pos > 0", True, int(built.get("n_pos", 0)) > 0),
                                ("pos_weight[TL_RED] > 0", True, (built.get("pos_weight") or 0.0) > 0.0),
                                ("md5", str(getattr(args, MD5_DEST, "")).strip().lower(), built.get("md5"))):
            if want != got:
                out.append(Mismatch(DEST, f"{what} {want}", got, "model._r10_light",
                                    "the TL_RED class is not trainable on the built model: the labels would reach a masked-off head"))
    return out


def register_dvb_levers(register) -> None:
    """Called by the trainer at import (the registry is pinned two-way against its parser)."""
    register(DEST, "built", dvb_check)
    register(MD5_DEST, "elsewhere", reason="the label store's md5, checked at load (`LightStore`): a different file is a different experiment; G-DVB's `built` check "
                                           "on r10_light_labels compares it to the md5 the build recorded")
