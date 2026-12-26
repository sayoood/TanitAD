#!/usr/bin/env python3
"""build_r10_light_labels -- refcv10 P7(d): the NAVSIM red-light label store for the TL_RED goal head (LABELS ONLY, no new model input).

For every NAVSIM token it emits ``(y, w)`` for goal cell 17 (``TRAFFIC_LIGHT_REACT_RED`` in ``TACTICAL_GOAL_TOKENS_V7``):

* ``y = 1``  iff a RED light controls a lane connector on the EGO ROUTE within 40 m ahead of the front bumper (``cap_geom._light_slice``: ``cap6_light == 1`` and
  ``cap6_state == "red"``), else 0;
* ``w = 1``  for every token that was LABELLED (the absence of a red light on the route is a measured negative, not a gap), ``w = 0`` for a token with no record
  or an errored one (it supervises nothing). ``y = 1`` implies ``w = 1``.

RED ONLY. OpenScene stores ``is_red = (status == RED)`` per ``(lane_connector_id, frame)``; NAVSIM has no yellow state, so the YELLOW / GREEN / colourless TL goal
tokens are NOT touched and stay unsupervised.

THE INSTANT -- the choice this docstring exists to state (PI ruling 2026-08-03: "for ground truth ... you can use both ego and other label, for inference only
vision"). Ground truth may use the map, the route and the future; the RED STATE, however, is read AT THE TOKEN'S OWN FRAME ``t0`` -- ``frame["traffic_lights"]`` of
the log frame whose token it is, the same frame whose BEV / image the window's NOW sees -- and NEVER a later frame's. A label of "red ahead at t0" is learnable from
the t0 image; "will be red when the ego arrives" is not, and would teach the head a future it cannot see. The ROUTE (the metric cache's ``centerline`` /
``route_lane_ids``) is privileged and may use the future: it is label-time only, exactly as the PhysicalAI release's labels are. The store is read by the trainer as a
TARGET and nowhere in the forward (``tanitad/refs/refcv10_light.py``); no goal input is added, so the situation classifier cannot leak into one.

TWO SOURCES, ONE SEMANTICS (both end in ``cap_geom._light_slice``):
  --cap-labels GLOB...   the capscorecard labeller's output (``cap_label.py`` -> ``cap_labels_<tag>.shardKofN.jsonl[.gz]``): per token ``lab.cap6_light`` /
                         ``lab.cap6_state``, already produced by ``_light_slice`` at the token's frame. CPU-only, no nuplan. This is what the fixtures and the tests use.
  --metric-cache-dir D --logs-root L --maps-root M --cap-code-dir C
                         the FULL build: per token, the log frame's ``traffic_lights`` + the metric cache + the nuPlan map -> ``cap_label.build_view`` ->
                         ``cap_geom._light_slice``. Needs the navsim-cpu venv (nuplan devkit + shapely) and a metric cache covering the tokens.

Token -> clip id: ``--token-table`` (``token_table_nt.json``, ``nt_labels.py``'s output: rows with ``token`` / ``clip_id``) -- the clip ids the v2 manifest and the trainer
use. Without it the clip id is the PROVISIONAL ``navtrain-<token>`` (stamped as such in the sidecar).

Output: ``<out>`` (an npz, DETERMINISTIC bytes: sorted rows, fixed zip timestamps) + ``<out>.json`` (md5, n_pos, n_tokens, n_labelled, the source paths and their md5s).
Refuses n_pos == 0 and a labelled fraction below ``--min-labelled`` (a masked subset is a counted, silent one otherwise).
"""
from __future__ import annotations

import argparse
import glob
import gzip
import hashlib
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from tanitad.refs import refcv10_light as L  # noqa: E402

BUILDER = "stack/scripts/build_r10_light_labels.py"


def _md5_bytes(b: bytes) -> str:
    return hashlib.md5(b).hexdigest()


def _open(p):
    return gzip.open(p, "rt", encoding="utf-8") if str(p).endswith(".gz") else open(p, "rt", encoding="utf-8")


def red_label(light: int, state: str) -> int:
    """The TL_RED target from `_light_slice`'s two outputs: a light on the route AND its state is `red`. `not_red` (green / yellow / unknown, all one value in
    OpenScene's boolean) is a measured negative."""
    return int(int(light) == 1 and str(state) == "red")


# ------------------------------------------------------------------------------------------------------------------ #
# source 1: the capscorecard labeller's output                                                                         #
# ------------------------------------------------------------------------------------------------------------------ #
def rows_from_cap_labels(paths) -> dict:
    """``{token: (y, w) | None}`` -- None for an ERRORED record (counted, never dropped). A record without ``lab.cap6_light`` is a schema mismatch and REFUSES."""
    out: dict = {}
    for p in paths:
        with _open(p) as fh:
            for ln in fh:
                if not ln.strip():
                    continue
                r = json.loads(ln)
                tok = str(r["token"])
                if tok in out:
                    raise SystemExit(f"[r10-light] token {tok} appears twice across --cap-labels ({p})")
                if "error" in r:
                    out[tok] = None
                    continue
                lab = r.get("lab") or {}
                if "cap6_light" not in lab or "cap6_state" not in lab:
                    raise SystemExit(f"[r10-light] {p}: record {tok} has no lab.cap6_light / lab.cap6_state: not a capscorecard cap_labels file")
                out[tok] = (red_label(lab["cap6_light"], lab["cap6_state"]), 1)
    return out


# ------------------------------------------------------------------------------------------------------------------ #
# source 2: the full build (metric cache + log frame + map -> _light_slice)                                            #
# ------------------------------------------------------------------------------------------------------------------ #
def light_slice_label(view, rear_origin, heading, cap_geom) -> tuple:
    """`(y, w=1)` for one token from a built `MapView`: ``cap_geom._light_slice(view, rear_origin, heading)`` -- the function the capscorecard's CAP-6 uses, unchanged."""
    s = cap_geom._light_slice(view, rear_origin, heading)
    return red_label(s["cap6_light"], s["cap6_state"]), 1


def rows_from_metric_cache(tokens, token_log, args) -> dict:
    """The FULL build. `tokens` iterable of token ids; `token_log` {token: log_name}. State at t0 = the token's OWN frame's `traffic_lights` (never a later frame)."""
    import pickle
    sys.path.insert(0, args.cap_code_dir)
    import cap_geom as G                                   # noqa: E402
    import cap_label as CL                                 # noqa: E402
    CL._stub_rasterio()
    from nuplan.common.maps.nuplan_map.map_factory import get_maps_api
    idx = {}
    for p in glob.glob(os.path.join(args.metric_cache_dir, "*", "*", "*", "metric_cache.pkl")):
        idx[os.path.basename(os.path.dirname(p))] = p
    maps, cache, out, nerr = {}, {}, {}, 0
    by_log: dict = {}
    for t in sorted(tokens):
        by_log.setdefault(token_log[t], []).append(t)
    for lg in sorted(by_log):
        sc = pickle.load(open(os.path.join(args.logs_root, lg + ".pkl"), "rb"))
        frames = {f["token"]: f for f in sc}
        for tok in by_log[lg]:
            try:
                frame = frames[tok]
                mname = frame["map_location"]
                if mname not in maps:
                    maps[mname] = get_maps_api(args.maps_root, args.map_version, mname)
                mc = CL.load_mc(idx[tok])
                lights = {int(i): bool(v) for i, v in frame["traffic_lights"]}          # THE STATE AT t0: this token's own frame
                view = CL.build_view(maps[mname], mc, lights)
                ra = mc.ego_state.rear_axle
                out[tok] = light_slice_label(view, (float(ra.x), float(ra.y), float(ra.heading)), float(ra.heading), G)
            except Exception as e:                                                      # noqa: BLE001 (counted, written as w = 0; never dropped silently)
                nerr += 1
                out[tok] = None
                print(f"[r10-light] {tok}: {type(e).__name__}: {str(e)[:120]}", flush=True)
        if len(out) % 2000 < len(by_log[lg]):
            print(f"[r10-light] {len(out)}/{len(tokens)} errors {nerr}", flush=True)
    return out


# ------------------------------------------------------------------------------------------------------------------ #
# the store                                                                                                           #
# ------------------------------------------------------------------------------------------------------------------ #
def read_token_table(path) -> dict:
    """`token_table_nt.json` -> ``{token: {"clip_id", "log_name"}}``. REFUSES a duplicate token or clip id."""
    d = json.load(_open(path))
    rows = d["rows"] if isinstance(d, dict) and "rows" in d else d
    out, cids = {}, set()
    for r in rows:
        tok, cid = str(r["token"]), str(r["clip_id"])
        if tok in out or cid in cids:
            raise SystemExit(f"[r10-light] {path}: token {tok} or clip id {cid} appears twice")
        cids.add(cid)
        out[tok] = {"clip_id": cid, "log_name": r.get("log_name")}
    return out


def build(labels: dict, token_table: dict | None, out_path, *, sources: dict, now_row: int = L.DEFAULT_NOW_ROW, min_labelled: float = 0.99) -> dict:
    """labels {token: (y, w) | None} (+ token table) -> the store + its sidecar JSON. Returns the sidecar dict."""
    if token_table is not None:
        universe = sorted(token_table)
        cid_of = {t: token_table[t]["clip_id"] for t in universe}
        cid_src = "token_table"
        stray = sorted(set(labels) - set(universe))
    else:
        universe = sorted(labels)
        cid_of = {t: f"navtrain-{t}" for t in universe}
        cid_src = "PROVISIONAL(navtrain-<token>)"
        stray = []
    y = np.zeros(len(universe), np.uint8)
    w = np.zeros(len(universe), np.uint8)
    n_err = n_missing = 0
    for i, t in enumerate(universe):
        if t not in labels:
            n_missing += 1
        elif labels[t] is None:
            n_err += 1
        else:
            y[i], w[i] = labels[t]
    n_lab = int(w.sum())
    frac = n_lab / max(len(universe), 1)
    if frac < min_labelled:
        raise SystemExit(f"[r10-light] ⛔ only {n_lab} of {len(universe)} tokens are labelled ({frac:.4f} < --min-labelled {min_labelled}; {n_missing} have no record, "
                         f"{n_err} errored): the head would train on a masked subset")
    if int((y & w).sum()) == 0:
        raise SystemExit("[r10-light] ⛔ n_pos == 0: no red-light positive in the store; the lever would reach nothing (refused)")
    meta = {"builder": BUILDER, "builder_md5": _md5_bytes(Path(__file__).read_bytes()), "now_row": int(now_row), "clip_id_source": cid_src,
            "source": sources, "n_error_records": n_err, "n_no_record": n_missing, "n_records_outside_table": len(stray),
            "semantics": "y = a RED light on the ego route within 40 m ahead at the token's own frame t0 (cap_geom._light_slice); w = labelled; RED only (no yellow on NAVSIM)"}
    info = L.write_store(out_path, universe, [cid_of[t] for t in universe], y, w, meta)
    side = {"schema": L.SCHEMA, "goal_token": L.GOAL_TOKEN, "goal_idx": L.GOAL_IDX, "npz": os.path.abspath(out_path), "md5": info["md5"], "n_tokens": info["n_tokens"],
            "n_pos": info["n_pos"], "n_labelled": info["n_labelled"], "labelled_frac": frac, "now_row": int(now_row), "clip_id_source": cid_src, "sources": sources,
            "n_error_records": n_err, "n_no_record": n_missing, "n_records_outside_table": len(stray), "builder": BUILDER, "builder_md5": meta["builder_md5"]}
    with open(str(out_path) + ".json", "w", encoding="utf-8", newline="\n") as fh:
        json.dump(side, fh, indent=2, sort_keys=True)
        fh.write("\n")
    return side


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", required=True, help="the .npz to write (+ <out>.json)")
    ap.add_argument("--token-table", default=None, help="token_table_nt.json (token -> clip_id); without it the clip ids are PROVISIONAL navtrain-<token>")
    ap.add_argument("--cap-labels", nargs="+", default=None, help="capscorecard cap_labels_*.jsonl[.gz] files / globs (source 1)")
    ap.add_argument("--metric-cache-dir", default=None, help="NAVSIM metric cache dir (source 2, the full build)")
    ap.add_argument("--logs-root", default=None, help="OpenScene navsim_logs/<split> dir of <log>.pkl (source 2)")
    ap.add_argument("--maps-root", default=None, help="nuPlan maps root (source 2)")
    ap.add_argument("--map-version", default="nuplan-maps-v1.0")
    ap.add_argument("--cap-code-dir", default=os.environ.get("CAP_CODE_DIR"), help="dir with cap_geom.py + cap_label.py (capscorecard code/) (source 2)")
    ap.add_argument("--now-row", type=int, default=L.DEFAULT_NOW_ROW, help="the v9 release row of the window NOW (nt_labels.py: k = 9); recorded, checked by the trainer")
    ap.add_argument("--min-labelled", type=float, default=0.99, help="refuse a store whose labelled fraction of the token table is below this")
    a = ap.parse_args(argv)
    sources: dict = {"token_table": None, "cap_labels": None, "metric_cache_dir": None, "logs_root": None, "maps_root": None, "cap_code_dir": None}
    tt = None
    if a.token_table:
        tt = read_token_table(a.token_table)
        sources["token_table"] = {"path": os.path.abspath(a.token_table), "md5": L.file_md5(a.token_table), "n_rows": len(tt)}
    if bool(a.cap_labels) == bool(a.metric_cache_dir):
        raise SystemExit("[r10-light] name exactly ONE source: --cap-labels, or --metric-cache-dir (+ --logs-root --maps-root --cap-code-dir)")
    if a.cap_labels:
        paths = sorted({p for g in a.cap_labels for p in (glob.glob(g) or [g])})
        labels = rows_from_cap_labels(paths)
        sources["cap_labels"] = [{"path": os.path.abspath(p), "md5": L.file_md5(p)} for p in paths]
    else:
        miss = [f for f in ("logs_root", "maps_root", "cap_code_dir") if not getattr(a, f)]
        if miss or tt is None:
            raise SystemExit(f"[r10-light] the full build needs --token-table and {['--' + m.replace('_', '-') for m in miss] or 'nothing else'}")
        labels = rows_from_metric_cache(tt.keys(), {t: r["log_name"] for t, r in tt.items()}, a)
        sources.update({"metric_cache_dir": os.path.abspath(a.metric_cache_dir), "logs_root": os.path.abspath(a.logs_root), "maps_root": os.path.abspath(a.maps_root),
                        "cap_code_dir": os.path.abspath(a.cap_code_dir)})
    side = build(labels, tt, a.out, sources=sources, now_row=a.now_row, min_labelled=a.min_labelled)
    print(json.dumps({k: side[k] for k in ("md5", "n_tokens", "n_pos", "n_labelled", "labelled_frac", "npz")}, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
