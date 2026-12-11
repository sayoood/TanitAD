#!/usr/bin/env python3
"""fan_dump_q -- L7-NS-1 step 1: the E-NS-HEAD fan roll (``fan_dump.py``, UNCHANGED, imported) PLUS a read-only forward hook that captures the per-candidate
query ``q`` [149, d] feeding the confidence head that produced the fan's ``refined_logits``.

    python fan_dump_q.py <pkg_code_dir> --fan-dump on [--expect-n 149] [--part-every 100] [--q-expect-passes 2] [--q-expect-parts 117,32] -- <run_bridge8 argv>

WHICH CALL (BUILD_NOTES.md, with file:line on tip 4141556b).  On A1's build (``--sampler ddim --f3-per-layer --f4-adaln --f5-emitting-conf``) the 149-wide
``refined_logits`` is NOT ``conf_head(q)``: ``conf_head`` (refc.py:2844) scores the 117-anchor classifier pass (``anchor_logits``).  The emitted fan is scored by the
sampler's last pass: ``_sample`` (refc.py:3150 ``self._decode_ctrl``) -> ``_decode_ctrl`` cascade branch (refc.py:2910 ``self.cascade.emit``, returns ``confs[-1]`` at :2923) -> ``CascadeHeads.emit(i, q)``
= ``conf_heads[i](q)`` (refcv6_diffusion.py:337) on the LAST layer, then ``refined = _apply_grafts(s_conf, terms, ...)`` (refc.py:3728).  So the tap is a forward hook on the
LAST cascade confidence head ``decoder.cascade.conf_heads[-1]`` (an ``nn.Linear(d, 1)``), whose INPUT is ``q`` and whose OUTPUT is ``conf_pre`` (= refined_logits minus the
graft terms).  Both are stored; ``refined_logits`` is the model's own output of the SAME forward.

Per forward the hook fires ``passes x parts`` times (DDIM ladder [10, 0] = 2 passes, ``len(ladder) = steps``; ``_r8_split`` decodes the 117 base candidates and the 32 appended extras in two calls,
refc.py:2784, enabled at :3523).  The EMITTING pass is the last ``len(parts)`` fires; their inputs are concatenated on the candidate axis (``torch.cat([q0, q1], 1)``, refc.py:2810).
Any other fire count / shape pattern REFUSES (the first token, i.e. in seconds).

The fan npz is written by ``fan_dump.FanDumper`` itself, so it is byte-for-byte the code path of the E-NS-HEAD roll (Q2 compares it with the banked fan).  This file only
subclasses it to add the hook; the hook reads (detach().float().cpu().numpy().copy()), consumes no RNG, returns None (never replaces an output).

OUTPUT, beside the fan npz:  ``q_<arm>.npz`` with ``token (U,)  seed (U,)  q (U,149,d) f32  refined_logits (U,149) f32  conf_pre (U,149) f32``  (sorted by token, same order as
``fan_<arm>.npz``; parts ``q_<arm>.part<NNNN>.npz`` every ``--part-every`` tokens, merged at the end, parts deleted only after the merged file re-reads equal).
``fan_dump_record.json`` gets a ``q_tap`` block; ``fan_dump_q_record.json`` holds the q-side record (d, graft statistics).
"""
from __future__ import annotations

import glob
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (HERE, os.environ.get("FANHEAD_CODE", ""), os.path.join(HERE, "..", "..", "fanhead_build", "code")):
    if _p and os.path.isdir(_p) and _p not in sys.path:
        sys.path.append(_p)
import fan_dump as FD  # noqa: E402  (the banked E-NS-HEAD dumper, unedited)

Q_RECORD = "fan_dump_q_record.json"
DEFAULT_PASSES = 2
DEFAULT_PARTS = (117, 32)


class QTapRefused(FD.DumpRefused):
    """The q tap fired an unexpected number of times / with unexpected shapes, or the merged q file disagrees with the fan.  Never caught by the harness."""


def assemble_q(fires: list, n_expected: int, passes: int, parts: tuple) -> tuple:
    """fires = [(q_in [1,n_i,d] f32, out [1,n_i,1] f32), ...] in call order for ONE forward.  Returns (q [n_expected,d], conf_pre [n_expected]) of the EMITTING (last) pass.
    Refuses on any deviation from ``passes x parts``."""
    n_exp_fires = int(passes) * len(parts)
    if len(fires) != n_exp_fires:
        raise QTapRefused(f"the q tap fired {len(fires)} times for one forward, expected {n_exp_fires} = {passes} passes x {len(parts)} parts {tuple(parts)} "
                          "(0 = the hook is on a head this forward never calls; override with --q-expect-passes / --q-expect-parts only after reading the pod smoke)")
    d = None
    for i, (qi, oi) in enumerate(fires):
        want = int(parts[i % len(parts)])
        if qi.ndim != 3 or qi.shape[0] != 1 or qi.shape[1] != want:
            raise QTapRefused(f"fire {i}: q input shape {tuple(qi.shape)}, expected (1, {want}, d)")
        if oi.shape != (1, want, 1):
            raise QTapRefused(f"fire {i}: head output shape {tuple(oi.shape)}, expected (1, {want}, 1)")
        d = qi.shape[2] if d is None else d
        if qi.shape[2] != d:
            raise QTapRefused(f"fire {i}: d {qi.shape[2]} != {d}")
    last = fires[-len(parts):]
    q = np.concatenate([f[0] for f in last], axis=1)[0]
    cp = np.concatenate([f[1] for f in last], axis=1)[0, :, 0]
    if q.shape != (n_expected, d) or cp.shape != (n_expected,):
        raise QTapRefused(f"assembled q {q.shape} / conf_pre {cp.shape} != ({n_expected}, d) / ({n_expected},)")
    if not (np.isfinite(q).all() and np.isfinite(cp).all()):
        raise QTapRefused("non-finite q or conf_pre in the emitting pass")
    return np.ascontiguousarray(q, np.float32), np.ascontiguousarray(cp, np.float32)


def find_last_conf_head(model):
    """The module whose INPUT is q: ``model.core.decoder.cascade.conf_heads[-1]`` (refc.py:2131 builds the cascade under f3_per_layer).  Refuses loudly otherwise."""
    dec = getattr(getattr(model, "core", None), "decoder", None)
    if dec is None:
        dec = getattr(model, "decoder", None)
    if dec is None:
        raise QTapRefused(f"no model.core.decoder on {type(model).__name__}: cannot place the q tap")
    casc = getattr(dec, "cascade", None)
    if casc is None or not len(getattr(casc, "conf_heads", [])):
        raise QTapRefused("the decoder has no F3 cascade (cascade is None): on this build the emitting confidence is conf_head, not a cascade head; "
                          "BUILD_NOTES.md section 1 applies to A1 only -- refusing rather than tapping a head that does not score refined_logits")
    return casc.conf_heads[-1]


class QFanDumper(FD.FanDumper):
    def __init__(self, out_dir, n_expected=FD.N_CAND, part_every=100, passes=DEFAULT_PASSES, parts=DEFAULT_PARTS):
        super().__init__(out_dir, n_expected, part_every)
        self.passes, self.parts = int(passes), tuple(int(p) for p in parts)
        if sum(self.parts) != self.n_expected:
            raise QTapRefused(f"--q-expect-parts {self.parts} sums to {sum(self.parts)}, not {self.n_expected}")
        self.fires: list = []
        self.hook_handle = None
        self.qbuf: dict = {}
        self.q_stats = {"n_tokens": 0, "d": None, "max_abs_graft_delta": 0.0, "n_tokens_graft_nonzero": 0, "fires_per_forward": self.passes * len(self.parts)}

    # -- the hook ----------------------------------------------------------------------------------------------
    def attach_model(self, model, *, tap: bool = True) -> None:
        super().attach_model(model, tap=tap)
        head = find_last_conf_head(model)
        dumper = self

        def q_hook(module, inputs, output):                  # READ-ONLY: returns None, so the output is never replaced
            dumper.fires.append((inputs[0].detach().float().cpu().numpy().copy(), output.detach().float().cpu().numpy().copy()))

        self.hook_handle = head.register_forward_hook(q_hook)

    def before_model(self, seed):
        r = super().before_model(seed)
        self.fires = []
        return r

    def after_model(self, tok, seed, arm, res):
        row = self.cur
        fires = self.fires
        if row is None:                                       # super() raises the precise refusal
            return super().after_model(tok, seed, arm, res)
        if "refined_logits" not in row:
            raise QTapRefused(f"{tok}: the forward output carries no refined_logits")
        q, cp = assemble_q(fires, self.n_expected, self.passes, self.parts)
        refined = np.asarray(row["refined_logits"], np.float32)
        delta = refined - cp
        super().after_model(tok, seed, arm, res)
        self.fires = []
        self.qbuf.setdefault(arm, []).append((tok, int(seed), q, refined, cp))
        st = self.q_stats
        st["n_tokens"] += 1
        st["d"] = int(q.shape[1])
        st["max_abs_graft_delta"] = max(st["max_abs_graft_delta"], float(np.abs(delta).max()))
        st["n_tokens_graft_nonzero"] += int(np.abs(delta).max() > 0.0)
        if len(self.qbuf[arm]) >= self.part_every:
            self.flush_q(arm)

    # -- persistence -------------------------------------------------------------------------------------------
    def flush_q(self, arm: str) -> None:
        items = self.qbuf.get(arm) or []
        if not items:
            return
        k = len(glob.glob(os.path.join(self.out_dir, f"q_{arm}.part*.npz")))
        path = os.path.join(self.out_dir, f"q_{arm}.part{k:04d}.npz")
        tmp = path + ".tmp.npz"
        np.savez(tmp, token=np.asarray([t for t, *_ in items]), seed=np.asarray([s for _, s, *_ in items], np.int64),
                 q=np.stack([i[2] for i in items]), refined_logits=np.stack([i[3] for i in items]), conf_pre=np.stack([i[4] for i in items]))
        os.replace(tmp, path)
        self.qbuf[arm] = []

    def finish(self) -> dict:
        if self.hook_handle is not None:
            self.hook_handle.remove()
        for arm in list(self.qbuf):
            self.flush_q(arm)
        rec = super().finish()
        for arm in rec:
            rec[arm]["q"] = merge_q_parts(self.out_dir, arm)
        return rec


def merge_q_parts(out_dir: str, arm: str) -> dict:
    """``q_<arm>.npz`` = earlier merged file (a previous launch) + parts, dedup by token (a duplicate must agree bit for bit), sorted by token; then cross-checked against
    ``fan_<arm>.npz``: same tokens in the same order, and ``refined_logits`` bit-equal.  Parts deleted only after the merged file re-reads equal."""
    final = os.path.join(out_dir, f"q_{arm}.npz")
    parts = sorted(glob.glob(os.path.join(out_dir, f"q_{arm}.part*.npz")))
    srcs = ([final] if os.path.exists(final) else []) + parts
    if not srcs:
        return {"arm": arm, "n_tokens": 0, "status": "NO_Q"}
    seen: dict = {}
    for p in srcs:
        z = np.load(p, allow_pickle=False)
        toks = [str(t) for t in z["token"]]
        arrs = {k: z[k] for k in ("seed", "q", "refined_logits", "conf_pre")}
        z.close()
        for i, t in enumerate(toks):
            row = {k: v[i] for k, v in arrs.items()}
            if t in seen:
                for k, v in row.items():
                    if not np.array_equal(v, seen[t][k]):
                        raise QTapRefused(f"token {t} dumped twice with different {k}")
                continue
            seen[t] = row
    toks = sorted(seen)
    cols = {k: np.stack([seen[t][k] for t in toks]) for k in ("seed", "q", "refined_logits", "conf_pre")}
    cols["token"] = np.asarray(toks)
    tmp = final + ".tmp.npz"
    np.savez(tmp, **cols)
    chk = np.load(tmp, allow_pickle=False)
    if [str(t) for t in chk["token"]] != toks or not np.array_equal(chk["q"], cols["q"]):
        raise QTapRefused(f"merged q_{arm}.npz does not re-read equal; parts kept")
    chk.close()
    os.replace(tmp, final)
    for p in parts:
        os.remove(p)
    fan = np.load(os.path.join(out_dir, f"fan_{arm}.npz"), allow_pickle=False)
    ftoks = [str(t) for t in fan["token"]]
    if ftoks != toks:
        raise QTapRefused(f"q_{arm}.npz tokens ({len(toks)}) != fan_{arm}.npz tokens ({len(ftoks)}) or order differs")
    if not np.array_equal(fan["refined_logits"], cols["refined_logits"]):
        raise QTapRefused(f"q_{arm}.npz refined_logits != fan_{arm}.npz refined_logits (they come from the same forward)")
    fan.close()
    return {"arm": arm, "n_tokens": len(toks), "d": int(cols["q"].shape[2]), "q_shape": list(cols["q"].shape), "file": final, "status": "PASS",
            "merged_from": [os.path.basename(p) for p in srcs]}


def _flag(argv, flag, default):
    return argv[argv.index(flag) + 1] if flag in argv else default


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--" not in argv:
        print("usage: fan_dump_q.py <pkg_code_dir> --fan-dump on [--expect-n 149] [--part-every 100] [--q-expect-passes 2] [--q-expect-parts 117,32] -- <run_bridge8 argv>",
              file=sys.stderr)
        return 2
    head = argv[:argv.index("--")]
    if _flag(head, "--fan-dump", None) != "on":
        print("ZZREFUSE_fandump_q_flag: --fan-dump on is mandatory (the q tap has no 'off' arm: use fan_dump.py for that)", file=sys.stderr)
        return 2
    passes = int(_flag(head, "--q-expect-passes", DEFAULT_PASSES))
    parts = tuple(int(x) for x in str(_flag(head, "--q-expect-parts", ",".join(map(str, DEFAULT_PARTS)))).split(","))
    holder = {}

    def factory(out, n_expected, part_every):
        holder["d"] = QFanDumper(out, n_expected, part_every, passes, parts)
        return holder["d"]

    orig_cls = FD.FanDumper
    FD.FanDumper = factory                                    # FD.main resolves FanDumper from its own module globals
    out = _flag(argv[argv.index("--") + 1:], "--out", None)
    t0 = time.time()
    try:
        rc = FD.main(argv)
    except FD.DumpRefused as e:
        print("ZZREFUSE_qtap " + str(e), flush=True)
        if out:
            os.makedirs(out, exist_ok=True)
            with open(os.path.join(out, Q_RECORD), "w", encoding="utf-8") as fh:
                json.dump({"verdict": "REFUSED", "error": str(e)}, fh, indent=1)
        return 4
    finally:
        FD.FanDumper = orig_cls
    dq = holder.get("d")
    rec = {"tool": "fan_dump_q.py", "verdict": "OK" if rc == 0 else "REFUSED", "rc": rc, "wall_s": round(time.time() - t0, 2),
           "q_expect_passes": passes, "q_expect_parts": list(parts), "hook": "decoder.cascade.conf_heads[-1] forward hook (input = q, output = conf_pre)",
           "stats": dq.q_stats if dq else None}
    if out:
        with open(os.path.join(out, Q_RECORD), "w", encoding="utf-8") as fh:
            json.dump(rec, fh, indent=1, default=str)
    print("ZZQDUMP " + json.dumps({"rc": rc, "d": rec["stats"] and rec["stats"]["d"], "n": rec["stats"] and rec["stats"]["n_tokens"],
                                   "graft_max_abs": rec["stats"] and rec["stats"]["max_abs_graft_delta"]}), flush=True)
    return rc


if __name__ == "__main__":
    sys.exit(main())
