"""refcv10 P7(b)+(c) / R10-REDHOLD -- the censored HOLD label at a red standstill, on the PhysicalAI line. Labels only: no model input, no new parameter.

Why this exists (P7_FINDINGS_AND_SPEC.md finding 7, MEASURED on the v9 train release, 909,651 rows / 4,572 clips)
-----------------------------------------------------------------------------------------------------------------
At a red standstill the v9 release labels HOLD 4,560 (46 %) and ACCELERATE 4,222 (43 %), because "ACCEL = departs within the look-ahead" and red propagation
ends 3 s before the stop does: the light state alone cannot flip the argmax. PI rulings 2026-12-06 (D2, D3, D5):
  D2  at a red standstill the label is HOLD-now (not "departs within the look-ahead");
  D3  a CENSORED HOLD (`lon_allowed = {HOLD}`, the exact label stays unlabelled) on the red-propagated rule-(c) candidates ONLY -- not on the non-red ones;
  D5  build both lines; the first trained arm follows the Thor order.
Rule (c) candidates = standstill (`v_now_ms < 0.3`), lon UNLABELLED (`lon_v7id < 0`), `h_obs_s >= 3`, not reversing, and the whole observed future stopped
(`v_hi_ms` finite and <= 0.5). 10,566 rows; the red-propagated subset is the 3,437 this module patches (all have an EMPTY allowed set today, so the patch adds a
label and never overwrites one). Rule (b) adds no rows beyond (c): it is the optional OVERSAMPLE of those windows (`--r10-redhold-oversample K`, default 0 = OFF).

What the trainer does with the store
------------------------------------
`--r10-redhold-labels <npz> --r10-redhold-labels-md5 <hex>`: in `V3Dataset.__getitem__`, right after the v9 targets, a window whose `(sid, k)` is in the store gets
`lon_allowed_v7 = {HOLD}` (v7 id 5, one bit) while `lon_v7` stays IGNORE. That is a PARTIAL label with a single member: `partial_label_loss` turns it into
`-log p(HOLD)`. Nothing else moves. A G3-excluded clip keeps an all-false mask; a window already carrying an exact label or a non-empty allowed set is returned
UNCHANGED (the patch never overwrites a release label).

Admissibility (PI 2026-08-03, both): labels may use ego / light state; inference is vision-only. The store is read as a TARGET only: no forward, no model input, no
goal input, and the TL -> lon edge (D1) is NOT built here.

REACHABILITY, one hop per line, each pinned in tests/test_r10_redhold.py
  argv `--r10-redhold-labels` / `--r10-redhold-labels-md5` (default None; BOTH named in the arm's argv) -> `pin_args` -> `attach_dataset(ds, args, release)` (train(), at the
  v9 join: `ds._r10_redhold`; refuses a store bound to another release) -> `attach_model` (`model._r10_redhold`, read by G-DVB) -> V3Dataset.__getitem__ -> `override_lon`
  -> `item["lon_allowed_v7"]` -> default collate -> `r8train.v9_partial_correction` -> `partial_label_loss` -> `.backward()` -> telemetry `r10_rh_n_hold` /
  `r10_rh_n_lon_sup` / `r10_rh_hold_nll` in the log row (G-LIVE reads them).
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import zipfile

import numpy as np

#: v7 lon id of HOLD (`vocab_v7.LON7`: FOLLOW, CRUISE, YIELD_MERGE, BRAKE_TO, CREEP, HOLD, ADAPT_SPEED_FOR_CURVE, ACCELERATE); pinned against the vocabulary by the tests
HOLD_V7 = 5
N_LON7 = 8
STANDSTILL_MS, H_MIN_S, V_HI_MAX_MS = 0.3, 3.0, 0.5

FLAG, DEST = "--r10-redhold-labels", "r10_redhold_labels"
MD5_FLAG, MD5_DEST = "--r10-redhold-labels-md5", "r10_redhold_labels_md5"
OS_FLAG, OS_DEST = "--r10-redhold-oversample", "r10_redhold_oversample"
SCHEMA = "tanitad.r10_redhold_labels/1"
ARRAYS = ("sid", "k", "row", "meta")


# ------------------------------------------------------------------------------------------------------------------ #
# the rule (c) selector: a pure function of release row arrays                                                         #
# ------------------------------------------------------------------------------------------------------------------ #
def select_rows(rows, red=None) -> dict:
    """Rule (c) over a release's row arrays (a mapping field -> array). Returns boolean masks ``{"standstill", "unlabelled", "cand", "cand_red"}``.
    ``red`` defaults to the release's own ``red_propagated`` (PhysicalAI line); another source (the NAVSIM line's light store) passes its own boolean row array."""
    g = lambda k: np.asarray(rows[k])
    v, c, h, vhi, rev = g("v_now_ms"), g("lon_v7id"), g("h_obs_s"), g("v_hi_ms"), g("reversing") > 0
    red = (g("red_propagated") > 0) if red is None else np.asarray(red, bool)
    st = v < STANDSTILL_MS
    un = st & (c < 0)
    cand = un & (h >= H_MIN_S) & ~rev & np.isfinite(vhi) & (vhi <= V_HI_MAX_MS)
    return {"standstill": st, "unlabelled": un, "cand": cand, "cand_red": cand & red}


def counts(rows, mask_red=None) -> dict:
    m = select_rows(rows, mask_red)
    al = np.asarray(rows["lon_allowed_v7"])
    return {"rows": int(len(m["standstill"])), "standstill": int(m["standstill"].sum()), "standstill_unlabelled": int(m["unlabelled"].sum()),
            "ruleC_candidates_all_standstill_unlabelled": int(m["cand"].sum()),
            "ruleC_candidates_with_red_propagated": int(m["cand_red"].sum()),
            "red_candidates_with_nonempty_allowed_set": int((m["cand_red"] & (al != 0)).sum()),
            "red_candidates_h_ge_8s": int((m["cand_red"] & (np.asarray(rows["h_obs_s"]) >= 8.0)).sum())}


# ------------------------------------------------------------------------------------------------------------------ #
# the store: a DETERMINISTIC npz (fixed zip timestamps, sorted rows) so its md5 is reproducible                        #
# ------------------------------------------------------------------------------------------------------------------ #
def file_md5(path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for blk in iter(lambda: fh.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def write_store(path, sid, k, row, meta: dict) -> dict:
    sid, k, row = np.asarray(sid, np.int64), np.asarray(k, np.int32), np.asarray(row, np.int64)
    if not (len(sid) == len(k) == len(row)):
        raise SystemExit("[r10-redhold] write_store: sid / k / row lengths disagree")
    order = np.lexsort((k, sid))
    sid, k, row = sid[order], k[order], row[order]
    if len(sid) > 1 and ((sid[1:] == sid[:-1]) & (k[1:] == k[:-1])).any():
        raise SystemExit("[r10-redhold] write_store: a (sid, k) key appears twice")
    meta = dict(meta, schema=SCHEMA, hold_v7=HOLD_V7, n_rows=int(len(sid)))
    arrs = {"sid": sid, "k": k, "row": row, "meta": np.asarray(json.dumps(meta, sort_keys=True))}
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as zf:
        for name in ARRAYS:
            buf = io.BytesIO()
            np.lib.format.write_array(buf, arrs[name], allow_pickle=False)
            zi = zipfile.ZipInfo(name + ".npy", date_time=(1980, 1, 1, 0, 0, 0))
            zi.compress_type, zi.external_attr = zipfile.ZIP_STORED, 0o644 << 16
            zf.writestr(zi, buf.getvalue())
    return {"path": str(path), "md5": file_md5(path), "n_rows": int(len(sid))}


class RedHoldStore:
    """The label store, md5-bound. Read-only, picklable. REFUSES a different file (md5), an empty set and a malformed one."""

    def __init__(self, path, expect_md5):
        self.path = str(path)
        if not expect_md5:
            raise SystemExit(f"[r10-redhold] {MD5_FLAG} is not set: the launch must bind the exact label file")
        self.md5 = file_md5(self.path)
        if self.md5 != str(expect_md5).strip().lower():
            raise SystemExit(f"[r10-redhold] ⛔ md5 mismatch: {self.path} is {self.md5}, the launch binds {expect_md5}: a different file is a different experiment")
        z = np.load(self.path, allow_pickle=False)
        miss = [a for a in ARRAYS if a not in z.files]
        if miss:
            raise SystemExit(f"[r10-redhold] {self.path} is not a {SCHEMA} store: missing {miss}")
        self.meta = json.loads(str(z["meta"]))
        if self.meta.get("schema") != SCHEMA or int(self.meta.get("hold_v7", -1)) != HOLD_V7:
            raise SystemExit(f"[r10-redhold] {self.path}: schema {self.meta.get('schema')!r} / hold_v7 {self.meta.get('hold_v7')!r} is not {SCHEMA!r} / {HOLD_V7}")
        self.sid, self.k, self.row = (np.asarray(z[a]) for a in ("sid", "k", "row"))
        self.n = int(len(self.sid))
        if self.n == 0:
            raise SystemExit(f"[r10-redhold] ⛔ {self.path} has 0 rows: the lever would reach nothing")
        self._ix = {(int(s), int(kk)) for s, kk in zip(self.sid, self.k)}

    def has(self, sid, k) -> bool:
        return (int(sid), int(k)) in self._ix


# ------------------------------------------------------------------------------------------------------------------ #
# argv contract                                                                                                       #
# ------------------------------------------------------------------------------------------------------------------ #
def is_on(args) -> bool:
    return bool(getattr(args, DEST, None))


def add_arguments(g) -> None:
    g.add_argument(FLAG, dest=DEST, type=str, default=None,
                   help="R10-REDHOLD (P7 c): the censored-HOLD store (`tanitad.r10_redhold_labels/1` npz built by scripts/build_r10_redhold_labels.py): the listed (sid, k) "
                        "windows get lon_allowed_v7 = {HOLD} (partial label, exact label stays IGNORE). Labels only. Needs --tac-decoder-v6, --w-tac-v6 > 0 and the v9 "
                        "release (--refcv8 --r8-v9-labels). Mutually required with --r10-redhold-labels-md5; default off")
    g.add_argument(MD5_FLAG, dest=MD5_DEST, type=str, default=None,
                   help="R10-REDHOLD: the label store's md5 (the launch binds the exact labels; mutually required with --r10-redhold-labels)")
    g.add_argument(OS_FLAG, dest=OS_DEST, type=int, default=0,
                   help="R10-REDHOLD rule (b): oversample the patched windows K-fold (K-1 extra copies appended to the window index). 0 = OFF (default); needs "
                        "--r10-redhold-labels; K >= 2")


def pin_args(args) -> None:
    """The lever's refusals, BOTH directions. OFF with no orphan flag: a no-op."""
    labels, md5, osk = getattr(args, DEST, None), getattr(args, MD5_DEST, None), int(getattr(args, OS_DEST, 0) or 0)
    if not labels and not md5 and not osk:
        return
    bad = []
    if not labels:
        bad.append(f"{MD5_FLAG} / {OS_FLAG} without {FLAG}: it would reach nothing (a dead flag)")
    if not md5:
        if labels:
            bad.append(f"{FLAG} without {MD5_FLAG}: the launch must bind the exact label file (the two flags are mutually required)")
    elif len(str(md5).strip()) != 32 or any(ch not in "0123456789abcdefABCDEF" for ch in str(md5).strip()):
        bad.append(f"{MD5_FLAG} {md5!r} is not a 32-hex md5")
    if osk < 0 or osk == 1:
        bad.append(f"{OS_FLAG} {osk} is not 0 (off) or >= 2")
    if labels:
        if not getattr(args, "tac_decoder_v6", False):
            bad.append("--tac-decoder-v6 is not set: the lon head this labels exists only in the v6 behaviour decoder (the label would reach nothing)")
        if not float(getattr(args, "w_tac_v6", 0.0) or 0.0) > 0.0:
            bad.append("--w-tac-v6 is not > 0: the lon term the label feeds is not in the loss (name a positive weight in the argv)")
        if not (getattr(args, "refcv8", False) and getattr(args, "r8_v9_labels", None)):
            bad.append("--refcv8 with --r8-v9-labels is not set: the patch sits on the v9 targets (`r8_v9_targets`)")
    if bad:
        raise SystemExit(f"[r10-redhold] {FLAG} refused:\n  - " + "\n  - ".join(bad))


# ------------------------------------------------------------------------------------------------------------------ #
# the dataset side                                                                                                    #
# ------------------------------------------------------------------------------------------------------------------ #
class RedHoldSource:
    def __init__(self, store: RedHoldStore):
        self.store = store


def _index_aligned_attrs(ds, n: int) -> list:
    """Names of dataset attributes that look index-aligned (a sized array / list of length ``n``, not ``index`` itself): extending ``ds.index`` would shift them."""
    out = []
    for name, val in vars(ds).items():
        if name in ("index", "episodes"):          # `episodes` is PER CLIP, not per window (equal length only under --window-starts first)
            continue
        try:
            if isinstance(val, (np.ndarray, list, tuple)) and len(val) == n and n > 1:
                out.append(name)
        except TypeError:
            pass
    return out


def attach_dataset(ds, args, release_md5: str) -> dict:
    """Train-time wiring (`train()`, after the v9 join). OFF: touches nothing, returns `{}`. Loads the store (md5 bound), REFUSES a store built against another release,
    counts how many of the run's windows are patched, REFUSES 0, sets `ds._r10_redhold`. With `--r10-redhold-oversample K` appends K-1 copies of each patched window to
    `ds.index` (REFUSED when an index-aligned attribute exists: it would be shifted)."""
    if not is_on(args):
        return {}
    store = RedHoldStore(getattr(args, DEST), getattr(args, MD5_DEST))
    if store.meta.get("release_md5") != release_md5:
        raise SystemExit(f"[r10-redhold] ⛔ the store was built against release {store.meta.get('release_md5')}, the run joins {release_md5}: a different row set")
    w = int(ds.window)
    hit_idx = []
    for i, (e_i, t) in enumerate(ds.index):
        ep = ds.episodes[e_i]
        if store.has(int(ep.episode_id), int(t) + w - 1 + int(ds._raw_offset(ep))):
            hit_idx.append(i)
    if not hit_idx:
        raise SystemExit(f"[r10-redhold] ⛔ none of the run's {len(ds.index)} windows is in the store ({store.n} rows): the labels would reach nothing "
                         f"(--window-starts / the train split do not cover the patched rows)")
    ds._r10_redhold = RedHoldSource(store)
    k_os, n_before = int(getattr(args, OS_DEST, 0) or 0), len(ds.index)
    if k_os >= 2:
        al = _index_aligned_attrs(ds, n_before)
        if al:
            raise SystemExit(f"[r10-redhold] ⛔ {OS_FLAG} extends ds.index but {al} are index-aligned and would shift: run the oversample before those joins")
        ds.index = list(ds.index) + [ds.index[i] for i in hit_idx] * (k_os - 1)
    return {"path": store.path, "md5": store.md5, "release_md5": release_md5, "n_store_rows": store.n, "n_windows": n_before, "n_patched_windows": len(hit_idx),
            "oversample": k_os, "n_windows_after": len(ds.index), "rule": store.meta.get("rule"), "builder": store.meta.get("builder")}


def override_lon(src: RedHoldSource, sid: int, k: int, lon, allowed, excluded: bool = False):
    """`lon_allowed_v7` ([8] bool) for the window: `{HOLD}` when `(sid, k)` is in the store, the window carries NO exact label (`lon < 0`) and NO allowed set, and the
    clip is not G3-excluded. Anything else is returned UNCHANGED (a NEW tensor either way: the release's arrays are never written through)."""
    import torch
    out = allowed.clone()
    if excluded or int(lon) >= 0 or bool(allowed.any()) or not src.store.has(sid, k):
        return out
    out[HOLD_V7] = True
    return out


def attach_model(model, args, stats: dict) -> None:
    """After the dataset is attached: `model._r10_redhold` (what G-DVB and the stamp read). OFF: nothing."""
    if not is_on(args):
        return
    model._r10_redhold = {"schema": SCHEMA, "md5": stats["md5"], "n_patched_windows": int(stats["n_patched_windows"]), "oversample": int(stats["oversample"])}


def attach_model_from_stamp(model, args, config: dict) -> None:
    """The EVAL loader's twin of `attach_model`: the same `model._r10_redhold`, from the run's config.json stamp. No labels are read at eval. OFF: nothing. A launch
    that declared the lever but whose config carries no stamp is REFUSED (the eval build would not be the train build: G-EVAL)."""
    if not is_on(args):
        return
    st = (config or {}).get("r10_redhold_labels")
    if not st:
        raise SystemExit("[r10-redhold] the argv declares --r10-redhold-labels but config.json carries no `r10_redhold_labels` stamp: the eval build cannot reproduce the train build")
    attach_model(model, args, {"md5": st["md5"], "n_patched_windows": st["n_patched_windows"], "oversample": st["oversample"]})


def stamp(model, args) -> dict | None:
    built = getattr(model, "_r10_redhold", None)
    if built is None:
        return None
    return dict(built, declared={"labels": getattr(args, DEST, None), "md5": getattr(args, MD5_DEST, None), "oversample": int(getattr(args, OS_DEST, 0) or 0)},
                hold_v7=HOLD_V7, scope="lon_allowed_v7 = {HOLD} on red-propagated rule-(c) windows; targets only; no model input, no new parameter")


def telemetry(lon_v7, lon_allowed, lon_logits=None) -> dict:
    """The patch's own log numbers (G-LIVE reads them), ALWAYS present when the lever is on: rows carrying exactly `{HOLD}` with no exact label (`n_hold`), rows with any
    lon supervision (`n_lon_sup`), and, with logits, the mean -log p(HOLD) over the `{HOLD}` rows (no_grad)."""
    import torch
    with torch.no_grad():
        al = lon_allowed.to(torch.bool).reshape(lon_allowed.shape[0], -1)
        only_hold = (lon_v7.reshape(-1) < 0) & al[:, HOLD_V7] & (al.sum(-1) == 1)
        out = {"r10_rh_n_hold": float(only_hold.sum()), "r10_rh_n_lon_sup": float(((lon_v7.reshape(-1) >= 0) | al.any(-1)).sum())}
        if lon_logits is not None:
            lp = torch.log_softmax(lon_logits.float().reshape(al.shape[0], -1), -1)[:, HOLD_V7]
            out["r10_rh_hold_nll"] = float((-lp * only_hold.float()).sum() / only_hold.float().sum().clamp_min(1.0))
        return out


# ------------------------------------------------------------------------------------------------------------------ #
# G-DVB                                                                                                                #
# ------------------------------------------------------------------------------------------------------------------ #
def dvb_check(model, args) -> list:
    """`built` lever: declared <=> `model._r10_redhold` exists, with patched windows > 0, the build's md5 the argv's and its oversample the argv's."""
    from tanitad.train.declared_vs_built import Mismatch
    declared, built = is_on(args), getattr(model, "_r10_redhold", None)
    out = []
    if declared != (built is not None):
        out.append(Mismatch(DEST, declared, built is not None, "model._r10_redhold", "argv and the build disagree"))
    if built is not None and declared:
        for what, want, got in (("n_patched_windows > 0", True, int(built.get("n_patched_windows", 0)) > 0),
                                ("md5", str(getattr(args, MD5_DEST, "")).strip().lower(), built.get("md5")),
                                ("oversample", int(getattr(args, OS_DEST, 0) or 0), int(built.get("oversample", -1)))):
            if want != got:
                out.append(Mismatch(DEST, f"{what} {want}", got, "model._r10_redhold", "the censored-HOLD labels on the built model are not what the argv declares"))
    return out


def oversample_check(model, args) -> list:
    """`built` lever (rule b): the oversample K on the argv equals the build's."""
    from tanitad.train.declared_vs_built import Mismatch
    want = int(getattr(args, OS_DEST, 0) or 0)
    built = getattr(model, "_r10_redhold", None)
    got = int(built["oversample"]) if built is not None else 0
    return [] if want == got else [Mismatch(OS_DEST, want, got, "model._r10_redhold", "argv and the build disagree on the oversample factor")]


def register_dvb_levers(register) -> None:
    """Called by the trainer at import (the registry is pinned two-way against its parser)."""
    register(DEST, "built", dvb_check)
    register(OS_DEST, "built", oversample_check)
    register(MD5_DEST, "elsewhere", reason="the label store's md5, checked at load (`RedHoldStore`): a different file is a different experiment; G-DVB's `built` check "
                                           "on r10_redhold_labels compares it to the md5 the build recorded")
