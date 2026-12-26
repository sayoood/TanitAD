#!/usr/bin/env python3
# DERIVED FOR SCR-REWEIGHT by code/build_scr_scripts.py from fanhead/code/fan_dump.py (named edits only; see EDITS there). Do not hand-edit.
"""fan_dump -- E-NS-HEAD step 1: record A1's own 149-candidate fan during an otherwise UNCHANGED ``run_bridge8`` roll.

    python fan_dump.py <pkg_code_dir> --fan-dump on|off [--expect-n 149] [--part-every 100] -- <run_bridge8 argv ...>

Same wrapper pattern as ``gate_knockout.py`` (X3): the banked bridge is imported unedited and three MODULE ATTRIBUTES of
``refcv8_bridge`` are replaced (``run_bridge8`` calls them as ``B.<name>``, the very module object patched here):

  * ``load_refcv8``  -- calls the ORIGINAL (strict load, G-DVB, premise checks all run), then replaces the returned model's
                        INSTANCE ``forward`` by a read-only tap.  ``model(fr, **kw)`` inside ``run_model8`` resolves
                        ``self.forward``, so the tap sees the raw output dict of the one forward the bridge makes.
                        HOOK = the model's own output keys ``anchor_traj [1,149,8,2]``, ``sel_idx [1]``, ``traj [1,8,2]`` (+ ``sel_score``,
                        ``refined_logits``, ``anchor_logits``, ``reach_keep`` when emitted): the same keys ``fan_roll_r8_pf.py`` /
                        ``fan_roll_r8_l7cap.py`` read off the same model (``refc.py:3940-3984``, ``DESIGN.md:110``).  No second forward.
  * ``scene_seed``   -- the ONLY call that sees the token next to the forward (``seed = B.scene_seed(spec["seed"], tok)`` immediately
                        before ``B.run_model8``); remembered as ``(token, seed)``.
  * ``run_model8``   -- calls the ORIGINAL unchanged (same RNG stream, same arguments), then pairs the tapped output with the pending
                        ``(token, seed)``.  PAIRING PROOF: the seed handed to ``run_model8`` must equal the one ``scene_seed`` just
                        returned (a hash of arm seed and token), and the tap must have fired EXACTLY once.  Zero fires = the hook is
                        unreachable from this caller = REFUSED, not a silent empty dump.

HARD IN-ROLL INVARIANTS (a violation aborts the roll on the FIRST token, i.e. in seconds, not after 1.5 h):
  I1 ``anchor_traj`` is exactly (149, 8, 2); I2 ``sel_idx`` in range and equals ``res["diag"]["sel_idx"]``;
  I3 ``traj`` equals the bridge's emitted ``traj_f32`` BIT FOR BIT; I4 ``anchor_traj[sel_idx]`` equals ``traj`` BIT FOR BIT
  (the fanceil C4 control, ``fan_control_r8.py``).  So the dump cannot differ from what the bridge emitted.

It does not change the emitted plan: the tap only READS (``detach().float().cpu()``), consumes no RNG, writes no tensor back.  The
SMOKE identity arm (``--fan-dump off`` vs ``on``, seams compared with ``x3_identity_check.py --tol 0``) proves it on the pod.

I5 (SCR-REWEIGHT) argmax of the e9-masked dumped ``sel_score_v3`` == ``sel_idx`` (needs TANITAD_R10_EVAL_RANK=blended in the environment).

OUTPUT (beside the seam, in ``--out``):  ``fan_<arm>.npz`` with ``token (U,)  seed (U,)  anchor_traj (U,149,8,2) f32  sel_idx (U,)  traj
(U,8,2) f32`` and, when the model emitted them, ``sel_score / refined_logits (U,149)``, ``anchor_logits (U,117)``, ``reach_keep (U,149)``.
Resumable: parts ``fan_<arm>.part<NNNN>.npz`` are written every ``--part-every`` tokens and merged (with any earlier ``fan_<arm>.npz``) at
the end; a token the bridge resumed past (rows already on disk) carries no fan and is REPORTED in ``fan_dump_record.json`` (K5 then fails
loudly rather than reading a partial fan).  After the roll every dumped row is cross-checked against the roll's own ``rows_<arm>.jsonl``.
"""
from __future__ import annotations

import glob
import json
import os
import sys
import time

import numpy as np

RECORD_NAME = "fan_dump_record.json"
N_CAND = 149
N_KNOT = 8
REQUIRED_KEYS = ("anchor_traj", "sel_idx", "traj", "sel_score_v3", "r10_term_logits")
OPTIONAL_KEYS = ("sel_score", "refined_logits", "anchor_logits", "reach_keep", "ceil_keep", "r8_emit_keep", "r10_sel_score")


def _check_i5(row, sel: int, tok: str) -> None:
    """I5: the dumped `sel_score_v3` (R10 eval rank mode = blended) ranked through the e9 masks reproduces the emitted pick."""
    if os.environ.get("TANITAD_R10_EVAL_RANK") != "blended":
        raise DumpRefused(f"I5 {tok}: TANITAD_R10_EVAL_RANK={os.environ.get('TANITAD_R10_EVAL_RANK')!r} (the dump is only defined under `blended`)")
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import scr_core as S  # noqa: E402
    key = row["sel_score_v3"][None, :].astype(np.float64)
    rank = S.e9_rank_np(key, None if "reach_keep" not in row else row["reach_keep"][None], None if "ceil_keep" not in row else row["ceil_keep"][None],
                        None if "r8_emit_keep" not in row else row["r8_emit_keep"][None])
    if int(np.argmax(rank, axis=1)[0]) != sel:
        raise DumpRefused(f"I5 {tok}: argmax of the e9-masked dumped sel_score_v3 = {int(np.argmax(rank, axis=1)[0])} != emitted sel_idx {sel}")


class DumpRefused(RuntimeError):
    """The dump would be empty, mis-paired or different from the emitted plan.  Never caught by the harness."""


def _np(v):
    """tensor / ndarray -> ndarray on the host (no grad); duck-typed so the tests need no torch for the pure parts."""
    if hasattr(v, "detach"):
        v = v.detach().cpu().numpy()
    return np.asarray(v)


def row_from_output(out, n_expected: int = N_CAND) -> dict:
    """One scene's fan row out of the model's output dict (batch must be 1).  Floats -> float32 (bit-exact for an fp32 model), sel_idx -> int."""
    if not hasattr(out, "get"):
        raise DumpRefused(f"model output is {type(out).__name__}, not a mapping: no fan keys to read")
    row = {}
    for k in REQUIRED_KEYS + OPTIONAL_KEYS:
        v = out.get(k)
        if v is None:
            if k in REQUIRED_KEYS:
                raise DumpRefused(f"model output carries no {k!r} (keys: {sorted(out.keys())[:40]})")
            continue
        a = _np(v)
        if a.ndim == 0 or a.shape[0] != 1:
            raise DumpRefused(f"{k} has leading dim {a.shape[:1]}, expected batch 1 (the bridge forwards one scene)")
        a = a[0]
        if k == "sel_idx":
            row[k] = np.int64(a)
        elif a.dtype == np.bool_:
            row[k] = a.copy()
        else:
            row[k] = np.ascontiguousarray(a.astype(np.float32, copy=True))
    if row["anchor_traj"].shape != (n_expected, N_KNOT, 2):
        raise DumpRefused(f"anchor_traj {row['anchor_traj'].shape} != ({n_expected}, {N_KNOT}, 2)")
    if row["traj"].shape != (N_KNOT, 2):
        raise DumpRefused(f"traj {row['traj'].shape} != ({N_KNOT}, 2)")
    sel = int(row["sel_idx"])
    if not 0 <= sel < n_expected:
        raise DumpRefused(f"sel_idx {sel} outside [0, {n_expected})")
    return row


class FanDumper:
    """Collects (token, seed, fan row) per arm, flushes resumable parts, merges and cross-checks at the end."""

    def __init__(self, out_dir: str, n_expected: int = N_CAND, part_every: int = 100):
        self.out_dir = out_dir
        self.n_expected = int(n_expected)
        self.part_every = int(part_every)
        self.pending = None            # (token, seed) set by scene_seed
        self.cur = None                # the row tapped from the forward of the scene in flight
        self.n_fwd = 0                 # taps fired for the scene in flight
        self.model_tapped = False
        self.buf: dict = {}            # arm -> list of (token, seed, row)
        self.n_total: dict = {}
        os.makedirs(out_dir, exist_ok=True)

    # -- hooks -------------------------------------------------------------------------------------------------
    def attach_model(self, model, *, tap: bool = True) -> None:
        """Replace the model's instance forward by a read-only tap.  ``tap=False`` exists ONLY for the deliberate-regression test."""
        if not tap:
            return
        orig = model.forward
        dumper = self

        def forward_tap(*a, **k):
            out = orig(*a, **k)
            dumper.on_forward(out)
            return out

        model.forward = forward_tap
        self.model_tapped = True

    def note_scene(self, token: str, seed) -> None:
        self.pending = (str(token), int(seed))

    def on_forward(self, out) -> None:
        self.n_fwd += 1
        if self.n_fwd == 1:
            self.cur = row_from_output(out, self.n_expected)

    def before_model(self, seed) -> tuple:
        if self.pending is None:
            raise DumpRefused("run_model8 without a preceding scene_seed: the token of this forward is unknown")
        tok, s = self.pending
        if int(seed) != s:
            raise DumpRefused(f"run_model8 seed {seed} != the seed scene_seed returned for {tok} ({s}): the (token, forward) pairing is broken")
        self.pending = None
        self.cur = None
        self.n_fwd = 0
        return tok, s

    def after_model(self, tok: str, seed: int, arm: str, res: dict) -> None:
        if self.n_fwd != 1 or self.cur is None:
            raise DumpRefused(f"the forward tap fired {self.n_fwd} times for {tok} (must be exactly 1; 0 = the tap is unreachable from this "
                              f"caller: model_tapped={self.model_tapped})")
        row = self.cur
        sel = int(row["sel_idx"])
        diag_sel = (res.get("diag") or {}).get("sel_idx")
        if diag_sel is None or int(diag_sel) != sel:
            raise DumpRefused(f"I2 {tok}: tapped sel_idx {sel} != bridge diag sel_idx {diag_sel}")
        emitted = np.asarray(res["traj_f32"], np.float32)
        if not np.array_equal(row["traj"], emitted):                       # I3
            raise DumpRefused(f"I3 {tok}: tapped traj != the bridge's emitted traj_f32 (max abs {np.abs(row['traj'] - emitted).max():.3g})")
        if not np.array_equal(row["anchor_traj"][sel], emitted):           # I4
            raise DumpRefused(f"I4 {tok}: anchor_traj[sel_idx] != the emitted traj (max abs {np.abs(row['anchor_traj'][sel] - emitted).max():.3g})")
        _check_i5(row, sel, tok)                                            # I5 (SCR-REWEIGHT)
        self.buf.setdefault(arm, []).append((tok, int(seed), row))
        self.n_total[arm] = self.n_total.get(arm, 0) + 1
        self.cur = None
        if len(self.buf[arm]) >= self.part_every:
            self.flush(arm)

    # -- persistence -------------------------------------------------------------------------------------------
    def flush(self, arm: str) -> None:
        items = self.buf.get(arm) or []
        if not items:
            return
        k = len(glob.glob(os.path.join(self.out_dir, f"fan_{arm}.part*.npz")))
        path = os.path.join(self.out_dir, f"fan_{arm}.part{k:04d}.npz")
        _save_items(path, arm, items)
        self.buf[arm] = []

    def finish(self) -> dict:
        """Flush, merge parts, cross-check against rows_<arm>.jsonl.  Returns the per-arm record."""
        rec = {}
        on_disk = {os.path.basename(p)[len("rows_"):-len(".jsonl")] for p in glob.glob(os.path.join(self.out_dir, "rows_*.jsonl"))}
        on_disk -= {"PRIOR_ha0p", "R8_RT"}                 # derived arms never forward
        for arm in sorted(set(self.buf) | set(self.n_total) | on_disk):
            self.flush(arm)
            rec[arm] = merge_parts(self.out_dir, arm)
            rec[arm]["rows_crosscheck"] = verify_against_rows(self.out_dir, arm)
            rec[arm]["tokens_tapped_this_launch"] = self.n_total.get(arm, 0)
        return rec


def _save_items(path: str, arm: str, items: list) -> None:
    keys = set(items[0][2])
    for _, _, r in items:
        if set(r) != keys:
            raise DumpRefused("rows of one arm carry different key sets (a model emitting keys intermittently)")
    out = {"token": np.asarray([t for t, _, _ in items]), "seed": np.asarray([s for _, s, _ in items], np.int64),
           "arm": np.asarray(arm), "n_candidates": np.asarray(items[0][2]["anchor_traj"].shape[0])}
    for k in sorted(keys):
        out[k] = np.stack([r[k] for _, _, r in items])
    tmp = path + ".tmp.npz"
    np.savez_compressed(tmp, **out)
    os.replace(tmp, path)


def merge_parts(out_dir: str, arm: str) -> dict:
    """``fan_<arm>.npz`` = earlier merged file (a previous launch) + every ``fan_<arm>.part*.npz``, deduplicated by token (a duplicate must
    agree bit for bit), sorted by token.  The parts are deleted (by literal path) only after the merged file re-reads equal."""
    final = os.path.join(out_dir, f"fan_{arm}.npz")
    parts = sorted(glob.glob(os.path.join(out_dir, f"fan_{arm}.part*.npz")))
    srcs = ([final] if os.path.exists(final) else []) + parts
    if not srcs:
        return {"arm": arm, "n_tokens": 0, "merged_from": []}
    cols: dict = {}
    seen: dict = {}
    for p in srcs:
        z = np.load(p, allow_pickle=False)
        toks = [str(t) for t in z["token"]]
        arrs = {k: z[k] for k in z.files}
        z.close()
        for i, t in enumerate(toks):
            row = {k: v[i] for k, v in arrs.items() if k not in ("arm", "n_candidates") and v.shape[:1] == (len(toks),)}
            if t in seen:
                for k, v in row.items():
                    if not np.array_equal(v, seen[t][k]):
                        raise DumpRefused(f"token {t} dumped twice with different {k}")
                continue
            seen[t] = row
    toks = sorted(seen)
    for k in seen[toks[0]]:
        cols[k] = np.stack([seen[t][k] for t in toks])
    cols["token"] = np.asarray(toks)
    cols["arm"] = np.asarray(arm)
    cols["n_candidates"] = np.asarray(cols["anchor_traj"].shape[1])
    tmp = final + ".tmp.npz"
    np.savez_compressed(tmp, **cols)
    chk = np.load(tmp, allow_pickle=False)
    if [str(t) for t in chk["token"]] != toks or not np.array_equal(chk["anchor_traj"], cols["anchor_traj"]):
        raise DumpRefused(f"merged fan_{arm}.npz does not re-read equal; parts kept")
    chk.close()
    os.replace(tmp, final)
    for p in parts:                                   # own temp data of this tool: delete after the verified merge
        os.remove(p)
    return {"arm": arm, "n_tokens": len(toks), "merged_from": [os.path.basename(p) for p in srcs], "file": final,
            "keys": sorted(k for k in cols if k not in ("arm",))}


def verify_against_rows(out_dir: str, arm: str) -> dict:
    """Every dumped token must match the roll's own ``rows_<arm>.jsonl``: knots == traj bit for bit, seed and sel_idx equal."""
    fp = os.path.join(out_dir, f"fan_{arm}.npz")
    rp = os.path.join(out_dir, f"rows_{arm}.jsonl")
    if not os.path.exists(fp) or not os.path.exists(rp):
        return {"status": "NO_FILES", "fan": os.path.exists(fp), "rows": os.path.exists(rp)}
    rows = {}
    for ln in open(rp, encoding="utf-8"):
        if ln.strip():
            r = json.loads(ln)
            rows[r["token"]] = r
    z = {k: v for k, v in np.load(fp, allow_pickle=False).items()}
    bad = []
    n_model_rows = sum(1 for r in rows.values() if r.get("source") == "refcv8")
    for i, t in enumerate(z["token"]):
        t = str(t)
        r = rows.get(t)
        if r is None or r.get("source") != "refcv8":
            bad.append((t, "no refcv8 row"))
        elif not np.array_equal(np.asarray(r["knots"], np.float32), z["traj"][i]):
            bad.append((t, "knots != traj"))
        elif int(r["diag"]["sel_idx"]) != int(z["sel_idx"][i]) or int(r["seed"]) != int(z["seed"][i]):
            bad.append((t, "sel_idx/seed"))
    return {"status": "PASS" if not bad else "FAIL", "n_fan": int(len(z["token"])), "n_refcv8_rows": n_model_rows,
            "n_model_rows_without_fan": n_model_rows - int(len(z["token"])) if not bad else None, "bad": bad[:10]}


# ---------------------------------------------------------------------------------------------------------------------
def install(B, dumper: FanDumper, *, tap_model: bool = True) -> dict:
    """Patch the three module attributes of the (imported) ``refcv8_bridge`` module ``B``.  Returns the originals (for the tests)."""
    orig = {"load_refcv8": B.load_refcv8, "scene_seed": B.scene_seed, "run_model8": B.run_model8}

    def load_refcv8_fan(ckpt, config, device="cpu", precision="auto"):
        out = orig["load_refcv8"](ckpt, config, device, precision)
        dumper.attach_model(out[0], tap=tap_model)
        return out

    def scene_seed_fan(arm_seed, tok):
        s = orig["scene_seed"](arm_seed, tok)
        dumper.note_scene(tok, s)
        return s

    def run_model8_fan(model, rows_u8, decl, nav, vmax, hist_poses, grid, valid, steps, seed, device, r8_nav=None):
        tok, s = dumper.before_model(seed)
        res = orig["run_model8"](model, rows_u8, decl, nav, vmax, hist_poses, grid, valid, steps, seed, device, r8_nav=r8_nav)
        dumper.after_model(tok, s, decl["_arm"], res)
        return res

    B.load_refcv8, B.scene_seed, B.run_model8 = load_refcv8_fan, scene_seed_fan, run_model8_fan
    return orig


def _argv_value(argv: list, flag: str, default=None):
    return argv[argv.index(flag) + 1] if flag in argv else default


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--" not in argv:
        print("usage: fan_dump.py <pkg_code_dir> --fan-dump on|off [--expect-n 149] [--part-every 100] -- <run_bridge8 argv>", file=sys.stderr)
        return 2
    cut = argv.index("--")
    head, bargv = argv[:cut], argv[cut + 1:]
    flag = _argv_value(head, "--fan-dump")
    if not head or flag not in ("on", "off"):
        print("ZZREFUSE_fandump_flag: --fan-dump on|off is mandatory (no default)", file=sys.stderr)
        return 2
    code = head[0]
    on = flag == "on"
    n_expected = int(_argv_value(head, "--expect-n", N_CAND))
    part_every = int(_argv_value(head, "--part-every", 100))
    out = _argv_value(bargv, "--out")
    sys.path.insert(0, code)
    t0 = time.time()
    import refcv8_bridge as B  # noqa: E402  (the banked bridge, unedited)
    import run_bridge8 as RB8  # noqa: E402  (imports the same module object, so the patched attributes are what it calls)
    dumper = FanDumper(out, n_expected, part_every) if on else None
    if on:
        install(B, dumper)
    rc = RB8.main(bargv)
    rec = {"fan_dump_flag": flag, "rc": rc, "wall_s": round(time.time() - t0, 2), "bridge_argv": bargv, "tool": "fan_dump.py",
           "n_expected_candidates": n_expected, "hook": "refcv8_bridge.load_refcv8 -> instance model.forward tap; scene_seed -> token; run_model8 -> pairing"}
    bad = False
    if on:
        arms = dumper.finish()
        rec["arms"] = arms
        bad = (not arms) or any(c.get("status") == "FAIL" or (c.get("status") == "NO_FILES" and c.get("rows"))
                                for c in (a.get("rows_crosscheck", {}) for a in arms.values()))
        rec["verdict"] = "REFUSED" if bad else "OK"
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, RECORD_NAME if on else "fan_dump_record_off.json"), "w", encoding="utf-8") as fh:
        json.dump(rec, fh, indent=1, default=str)
    print("ZZFANDUMP " + json.dumps({"flag": flag, "rc": rc, "verdict": rec.get("verdict"),
                                     "n": {a: v.get("n_tokens") for a, v in rec.get("arms", {}).items()}}), flush=True)
    return rc if not bad else 4


if __name__ == "__main__":
    sys.exit(main())
