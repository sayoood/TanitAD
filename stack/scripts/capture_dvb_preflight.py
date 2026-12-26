#!/usr/bin/env python
"""Capture-point G-DVB preflight (MM 2026-12-08): judge, at BIND time and on CPU, exactly what the launch gate's G-DVB judges on the CAPTURED model.

WHY (MEASURED 2026-12-08): the R10-SCR gate at b2f076ce refused on G-DVB + G-EVAL after the bind (~2 h of Thor GPU) because `train()` attached the heads after
`launch_gate.trainer_capture(T, "model")`'s stop (fixed at 1fd86c8c). The G-DVB half of that needs only a CPU model build, no data, no GPU.

HOW: it does not re-implement the judgement. It builds the same `Ctx` that `launch_gate.cmd_run` builds (launch_gate.py:12985-13083: the tree, the argv, the profile, the
options incl. the profile's default nav-tau record) and calls `launch_gate.job_model(ctx, ["G-DVB"])` (launch_gate.py:~10040), the very function the gate's model job runs:
sentinel argv `_sentinel_argv` (:9990), `run_trainer_until(T, argv, "model")` (:10103), the dose-controller `*_for_dvb` attaches and `judge_dvb` (:10200-10206), plus the
profile's argv-only and built-model rules. `child_bootstrap` (:2857) pins `tanitad` to the tree under test, as the gate's child does.

Usage: capture_dvb_preflight.py --tree <launch tree> --argv-file <filled argv json> [--profile P] [--out result.json] [--omp N]
Prints ZZCAPDVB-PASSZZ | ZZCAPDVB-FAILZZ <n> mismatches (+ one line per mismatch) | ZZCAPDVB-ERRORZZ <why>. Exit 0 / 1 / 2 (2 = could not judge; never a PASS).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
import traceback
from pathlib import Path

# CPU only, set BEFORE torch is imported. "-1", never "": an empty value DELETES it on Windows (launch_gate._child_env).
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("PYTHONIOENCODING", "utf-8")

#: a profile is inferred ONLY from a key the argv file itself carries; the kits pass --profile explicitly.
_PROFILE_KEYS = ("profile",)


def _err(msg: str, out: str | None = None) -> int:
    print(f"ZZCAPDVB-ERRORZZ {msg}")
    if out:
        try:
            Path(out).write_text(json.dumps({"verdict": "ERROR", "why": msg}, indent=1), encoding="utf-8")
        except OSError:
            pass
    return 2


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tree", required=True)
    ap.add_argument("--argv-file", required=True)
    ap.add_argument("--profile", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--omp", type=int, default=4)
    # MM 2026-12-08: the dev box judges an argv whose model-build inputs are Thor paths (`--anchors` /home/nvidia/data/...): map them as
    # `launch_gate.py run --path-map` does, so the preflight can run OFF Thor while Thor trains (no Python/RAM job on a training Thor).
    ap.add_argument("--path-map", action="append", default=[], metavar="FROM=TO", help="repeatable; as launch_gate.py run --path-map")
    try:
        a = ap.parse_args(argv)
    except SystemExit as e:                                   # argparse exits 2 on a usage error: that is an ERROR, never a PASS
        return 2 if e.code else 0
    try:
        tree = Path(a.tree).resolve()
        if not (tree / "stack" / "scripts" / "launch_gate.py").is_file():
            return _err(f"--tree {a.tree}: no stack/scripts/launch_gate.py in it", a.out)
        for p in (tree / "taniteval", tree / "stack", tree / "stack" / "scripts"):     # the tree's own launch_gate + tanitad first
            if str(p) not in sys.path:
                sys.path.insert(0, str(p))
        sys.dont_write_bytecode = True
        import launch_gate as LG
        here = os.path.normcase(os.path.realpath(LG.__file__))
        if not here.startswith(os.path.normcase(os.path.realpath(tree / "stack")) + os.sep):
            return _err(f"launch_gate imported from {here}, not from the tree {tree}", a.out)
        argv_list = LG.load_argv_file(a.argv_file)
        profile = a.profile
        if not profile:
            raw = json.loads(Path(a.argv_file).read_text(encoding="utf-8"))
            profile = next((raw[k] for k in _PROFILE_KEYS if isinstance(raw, dict) and isinstance(raw.get(k), str)), None)
        if not profile or profile not in LG.PROFILES:
            return _err(f"profile {profile!r} is not a launch_gate profile (pass --profile)", a.out)
        prof = LG.PROFILES[profile]
        options = {"cpu_only": True, "omp": int(a.omp), "min_free_gb": 0.0, "nav_tau_record": None, "clock_reference": [], "gate_inputs": {}}
        if prof.get("nav_tau_record_default"):                 # as cmd_run (launch_gate.py:13039-13043)
            dflt = LG._resolve_repo_rel(tree, prof["nav_tau_record_default"])
            if dflt.is_file():
                options["nav_tau_record"] = str(dflt)
        pmap = [list(x) for x in LG.parse_path_map(a.path_map)]
        work = Path(tempfile.mkdtemp(prefix="capdvb_"))
        ctx = LG.Ctx(profile=profile, tree=str(tree), commit="0" * 40, argv=argv_list, out_dir=str(work), path_map=pmap, tree_sha256="preflight",
                     argv_sha256=LG.argv_sha256(argv_list), options=options, arm=None)
        info = LG.child_bootstrap(ctx)
        try:
            evs = LG.job_model(ctx, ["G-DVB"])
        finally:                                              # the sentinel scratch is this run's own temp: never left behind
            shutil.rmtree(work, ignore_errors=True)
        ev = evs.get("G-DVB")
        if ev is None:
            return _err("job_model returned no G-DVB evidence", a.out)
        status, reasons = ev.get("status"), [str(r) for r in (ev.get("reasons") or [])]
        res = {"verdict": status, "profile": profile, "argv_file": str(a.argv_file), "tree": str(tree), "reasons": reasons, "child": info,
               "build_s": (ev.get("details") or {}).get("build_s"), "model_params": (ev.get("details") or {}).get("model_params")}
        if a.out:
            Path(a.out).parent.mkdir(parents=True, exist_ok=True)
            Path(a.out).write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
        if status == "PASS" and not reasons:
            print("ZZCAPDVB-PASSZZ")
            return 0
        if status == "FAIL" or reasons:
            print(f"ZZCAPDVB-FAILZZ {len(reasons)} mismatches")
            for r in reasons:
                print("  " + r.replace("\n", " ")[:600])
            return 1
        return _err(f"G-DVB evidence status {status!r}", a.out)
    except BaseException as e:                                # noqa: BLE001 -- an error that prevents judging is never a PASS
        if isinstance(e, KeyboardInterrupt):
            raise
        return _err(f"{type(e).__name__}: {e} | {traceback.format_exc()[-600:]}".replace("\n", " "), a.out)


if __name__ == "__main__":
    sys.exit(main())
