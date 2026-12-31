#!/usr/bin/env python3
"""wrong_token_wrap -- K5 clause 2 on B_POD: the feed-the-wrong-token mutation (TURN_L <-> TURN_R swapped) applied to ONE roll WITHOUT
setting ``R8_MUTATION``.

WHY THIS EXISTS (finding F1, RUNBOOK_X2X3 step 6): ``x2x3_roll_sample.sh`` exports ``R8_MUTATION=$X2X3_MUTATION`` and ``run_bridge8.main``
then refuses (``sys.exit("[bridge8] R8_MUTATION is set -- a mutation-test environment never runs a checkpoint")``), so the kit route
``X2X3_MUTATION=wrong_token bash x2x3_roll_sample.sh ...`` can never produce a roll.  The banked bridge applies the mutation inside
``refcv8_bridge.nav_input8`` (``tok = {1: 2, 2: 1}.get(tok, tok)``); this wrapper reproduces exactly that one line by wrapping
``refcv8_bridge.nav_input8`` in-process (the gate_knockout.py pattern), after the ORIGINAL has validated the one-hot command.

    python wrong_token_wrap.py <pkg_code_dir> -- <run_bridge8 argv ...>

Refuses (rc 2) if no token was actually swapped (a turn-free sample would make the control vacuous).  Record: <out>/wrong_token_record.json.
Nothing on disk of the banked bridge or the kit changes.
"""
import json
import os
import sys
import time


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--" not in argv or not argv[0] or argv[0] == "--":
        print("usage: wrong_token_wrap.py <pkg_code_dir> -- <run_bridge8 argv>", file=sys.stderr)
        return 2
    if os.environ.get("R8_MUTATION"):
        print("ZZREFUSE_r8_mutation_env_set: this wrapper replaces the R8_MUTATION route; it must be unset", file=sys.stderr)
        return 2
    code = argv[0]
    bargv = argv[argv.index("--") + 1:]
    out = bargv[bargv.index("--out") + 1]
    sys.path.insert(0, code)
    t0 = time.time()
    import refcv8_bridge as B  # noqa: E402  (the banked bridge, unedited)
    import run_bridge8 as RB8  # noqa: E402  (same module object, so the patched attribute is what main() calls)
    rec = {"n_calls": 0, "n_swapped": 0, "n_follow_untouched": 0}
    orig = B.nav_input8

    def nav_input8_wrong_token(decl, arm):
        o = orig(decl, arm)                     # validates the one-hot, applies the LEGAL map (left 1, forward 0, right 2, unknown 0)
        rec["n_calls"] += 1
        if o.get("nav_index") in (1, 2):
            tok = {1: 2, 2: 1}[o["nav_index"]]  # the bridge's own mutation line, verbatim semantics
            rec["n_swapped"] += 1
            return dict(o, nav_index=tok, name=B.NAV_NAMES8[tok])
        rec["n_follow_untouched"] += 1
        return o

    B.nav_input8 = nav_input8_wrong_token
    rc = RB8.main(bargv)
    rec.update({"rc": rc, "wall_s": round(time.time() - t0, 2), "bridge_argv": bargv, "tool": "wrong_token_wrap.py"})
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "wrong_token_record.json"), "w", encoding="utf-8") as fh:
        json.dump(rec, fh, indent=1)
    print("ZZWT " + json.dumps({k: rec[k] for k in ("rc", "n_calls", "n_swapped")}), flush=True)
    if rc == 0 and rec["n_swapped"] == 0:
        print("ZZREFUSE_wt_vacuous: no turn token was swapped", file=sys.stderr)
        return 2
    return rc


if __name__ == "__main__":
    sys.exit(main())
