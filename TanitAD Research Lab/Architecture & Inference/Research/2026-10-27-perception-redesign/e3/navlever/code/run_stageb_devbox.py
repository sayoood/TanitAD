"""run_stageb_devbox.py -- PREREG_NAVGATE stage B on the DEV BOX (RTX 4060): D1's EMA with ONLY model.core.decoder.navc_gate overwritten, rolled through the SAME
ROLL stage the D1 read used (run_battery_r9_e2.py, tag E2_K2_pf, inference seeds 0,1).  MM 4a3d05 build agent, 2026-11-29.  Mirrors run_stageb_thor.sh (same arms,
same argv, same order); the Thor-only parts (flock, /home/nvidia pins, basecwd trick, GPU-empty loop) are replaced by the dev-box equivalents.

  python -X utf8 run_stageb_devbox.py --dry                       print every command and check every input; creates nothing, runs no python child
  python -X utf8 run_stageb_devbox.py --smoke                     GL only, ONE clip (--max-clips 1), seeds 0,1, out NAVGATE_B_SMOKE/; writes smoke_report.json (wall s, dump-key check vs the banked D1 dump)
  python -X utf8 run_stageb_devbox.py [--arms "GL G0 G1 G3 G10"] [--no-post]     the full run (detached: WMI Win32_Process.Create, CreateFlags 0x08000200, stdin NUL)

PER ARM (order GL G0 G1 G3 G10; GL is the paired base and must be among --arms):
  1. skip when complete (r9e2_dev_filter.json + both dump_s*/manifest.json + windows_s*.json); REFUSE (exit 3) when E2_K2_pf exists but is partial.
  2. gate copy via make_gate_ckpt.py (UNCHANGED, --expect-old 0.183394, CPU, under memgate).  The copies are KEPT (no deletion).
  3. memgate pre-check, THEN take the dev-box GPU lock (gpu_lock.acquire: waits for "no lock file" AND the smi rule; a lock held by another session is NEVER broken),
     run the roll under memgate, check both seeds' dump manifest.json + windows_s*.json, RELEASE the lock (try/finally).  The lock is held PER ARM, so other
     sessions' queued jobs interleave between arms.
AFTER ALL ARMS: the CPU families + distance-keeping rows per non-GL arm vs GL (r9e2_roll.sh 264-273 with GL as the paired base), then NAVGATE_B_DEV.done.
Status log: NAVGATE_B/ROLL_STATUS.txt (markers ZZSTAGEB-<EVENT>ZZ).  EXIT: 0 done | 3 abort | 4 refused/bad args | 5 dry run found a missing input.
Rules honoured: stage-only (no git), no pgrep/pkill, memgate before every python child, nothing deleted, paths literal.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

NB_ROOT = Path(os.environ.get("NAVGATE_B_DEV_ROOT", "F:/refcv9_e3/navgate_b"))
TREE = NB_ROOT / "tree_57abcfe2"                       # git archive 57abcfe2bb8d (stack, taniteval) + FlyWheels packages, blob-verified
INC = TREE / "FlyWheels/TanitAD_EvalFlyWheel/incoming"
D1 = NB_ROOT / "inputs/d1"                             # model_ema.pt + config.json from Thor r9e3-K2DC02-d1 (sha256-verified)
SPLIT = NB_ROOT / "inputs/split/DEV_HOLD_SPLIT.json"
LEAD = NB_ROOT / "inputs/lead/b1_eval_lead_block_k4_dt0p5_psync.npz"
REMAP = NB_ROOT / "inputs/refcv8_eval_remap_devbox_navgate.json"
REF_D1_DUMP = NB_ROOT / "inputs/ref_d1_dump"           # the banked Thor D1 dump_s0/s1 (key check only)
NB = NB_ROOT / "NAVGATE_B"
SMOKE = NB_ROOT / "NAVGATE_B_SMOKE"
CWD = NB_ROOT / "cwd"
GIT_BASH = "C:/Program Files/Git/bin/bash.exe"         # NOT shutil.which("bash"): that is WSL here
MEMGATE = NB_ROOT / "memgate.sh"                       # byte copy of the session memgate.sh (exit 75 below 5.5 GB commit free)
PY = "C:/Users/Admin/venvs/tanitad/Scripts/python.exe"
EVAL_KIT = "E:/refcv6_eval_kit"
OPS = TREE / "stack/ops/r9e2_read"
MAKE_GATE = Path(__file__).resolve().parent / "make_gate_ckpt.py"
KEY = "model.core.decoder.navc_gate"
GL_OLD = "0.183394"
SPLIT_SHA = "ca5af0203320aba4f89e09be81a6bf079d9d4d77708ccb8a3ca2a0ea57e8db0a"
D1_EMA_SHA = "cc64056698eedde8d3307f48e13c013c2b83fdcac657e7b1063a2008a256171c"
D1_CFG_SHA = "655326f4ab087f09437ac7dfce7d217de6de4e4da83b4cc904c2ec920a756868"
LABELS = Path(EVAL_KIT) / "data/v8labels/labels/s2_labels_v8_eval.jsonl.gz"
LABELS_SHA16 = "2c6abfe3370fcad5"
TAG = "E2_K2_pf"
VALUES = {"GL": "keep", "G0": "0.0", "G1": "1.0", "G3": "3.0", "G10": "10.0"}
ORDER = ["GL", "G0", "G1", "G3", "G10"]
LOCK_MAX_WAIT_S = 12 * 3600
GPU_LOCK_CODE = INC / "2026-09-28-refcv7-standard-tests/battery/code"

_UNSET = ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN", "HUGGINGFACE_HUB_TOKEN", "REFCV7_KIT", "REFCV7_REMAP_OVERRIDES", "REFCV7_REPO",
          "REFCV6_KIT", "REFCV6_REMAP_OVERRIDES", "REFCV6_REPO", "R8_NO_POSE_SYNC")      # = r9e2_roll.sh renv (line 89)


def fwd(p) -> str:
    return str(p).replace("\\", "/")


def pins() -> dict:
    """The ROLL's env pins, dev-box values (the Thor-to-dev-box map is in HANDOFF.md)."""
    return {"R9E2_TREE": fwd(TREE), "R8_LAUNCH_TREE": fwd(TREE), "R9E2_SPLIT": fwd(SPLIT), "R9E2_REMAP": fwd(REMAP),
            "R9E2_PF_CODE": fwd(INC / "2026-10-20-refcv8-perframe-final/code"),
            "PF_R8_CODE": fwd(INC / "2026-10-15-refcv8-milestone-battery/code"),
            "PF_NF_HOLD": fwd(INC / "2026-10-20-refcv8-nav-feed-fix"),
            "R8_EVAL_KIT": EVAL_KIT, "R9E2_OPS": fwd(OPS), "R9E2_LEAD_BLOCK": fwd(LEAD)}


def renv(extra_cpu: bool = False) -> dict:
    env = {k: v for k, v in os.environ.items() if k not in _UNSET}
    env.update(pins())
    env["PYTHONPATH"] = os.pathsep.join(fwd(TREE / p) for p in ("stack", "stack/scripts", "taniteval"))      # ';' on Windows
    env.update(PYTHONIOENCODING="utf-8", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", OMP_NUM_THREADS="6", HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
               HF_TOKEN_PATH="C:/nonexistent/hf_token")
    if extra_cpu:                                          # = r9e2_roll.sh penv (line 84): the CPU post steps read the loader through REFCV6_*
        env.update(REFCV6_KIT=EVAL_KIT, REFCV6_REMAP_OVERRIDES=fwd(REMAP), CUDA_VISIBLE_DEVICES="-1")
    return env


def sha256(p) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


class Abort(Exception):
    pass


class Status:
    def __init__(self, path: Path, dry: bool):
        self.path, self.dry = path, dry

    def ev(self, name: str, msg: str = "") -> None:
        line = f"{time.strftime('%Y-%m-%dT%H:%M:%S')} ZZSTAGEB-{name}ZZ {msg}"
        print(line, flush=True)
        if not self.dry:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(line + "\n")


def complete(out: Path, tag: str = TAG) -> bool:
    e = out / tag
    return all((e / p).is_file() and (e / p).stat().st_size > 0 for p in
               ("r9e2_dev_filter.json", "dump_s0/manifest.json", "dump_s1/manifest.json", "windows_s0.json", "windows_s1.json"))


def memgate_cmd(cmd: list) -> list:
    return [GIT_BASH, fwd(MEMGATE), *[str(c) for c in cmd]]


def run_gated(cmd, env, out_f, err_f, cwd, st: Status, what: str, max_wait_s: float = 4 * 3600, poll_s: float = 120) -> int:
    """Run <cmd> under memgate.sh.  rc 75 + the MEMGATE-REFUSED line = nothing ran: wait and retry (never bypass)."""
    t0 = time.time()
    while True:
        with open(out_f, "ab") as fo, open(err_f, "ab") as fe:
            fo.write(f"\n--- {time.strftime('%FT%T')} {what} ---\n".encode())
            rc = subprocess.run(memgate_cmd(cmd), env=env, cwd=str(cwd), stdin=subprocess.DEVNULL, stdout=fo, stderr=fe).returncode
        if rc != 75:
            return rc
        tail = Path(out_f).read_bytes()[-400:].decode("utf-8", "replace")
        if "MEMGATE-REFUSED" not in tail:
            return rc                                       # a real rc 75 from the child
        if time.time() - t0 > max_wait_s:
            raise Abort(f"MEMGATE: commit free stayed below the floor for {max_wait_s:.0f}s ({what})")
        st.ev("MEMGATE-WAIT", f"{what}: {tail.strip().splitlines()[-1][:160]}")
        time.sleep(poll_s)


def check_inputs(dry: bool, arms: list, st: Status) -> int:
    miss = 0

    def chk(p, what, sha=None, sha16=None):
        nonlocal miss
        p = Path(p)
        if not p.exists():
            miss += 1
            print(f"[MISSING] {what}: {p}")
            return
        if sha or sha16:
            got = sha256(p)
            if (sha and got != sha) or (sha16 and got[:16] != sha16):
                miss += 1
                print(f"[SHA-MISMATCH] {what}: {p} {got[:16]}")
                return
        print(f"[ok]      {what}: {p}")
    chk(D1 / "model_ema.pt", "D1 EMA (Thor sha256 pin)", D1_EMA_SHA)
    chk(D1 / "config.json", "D1 config (Thor sha256 pin)", D1_CFG_SHA)
    chk(SPLIT, "DEV_HOLD_SPLIT.json (pin)", SPLIT_SHA)
    chk(LABELS, "eval labels (sha16 pin)", sha16=LABELS_SHA16)
    chk(LEAD, "lead block (post step; Thor sha256 85941014...)", "85941014426ee1760db2fa5cf79bd44b01854ddd2b1811bc6b196f9f3e356a68")
    for what, p in (("eval cache", Path(EVAL_KIT) / "data/refcv6-b1-416x1024-eval139"), ("sam3 GT maps", Path(EVAL_KIT) / "data/sam3_gt_v3_eval"),
                    ("remap", REMAP), ("memgate.sh", MEMGATE), ("venv python", Path(PY)), ("git bash", Path(GIT_BASH)), ("make_gate_ckpt.py", MAKE_GATE),
                    ("driver", OPS / "run_battery_r9_e2.py"), ("child", OPS / "roll_seed_r9_e2.py"), ("families", TREE / "stack/scripts/r9_e2_families.py"),
                    ("distkeep", TREE / "stack/scripts/r9_e2_distkeep.py"), ("gpu_lock", GPU_LOCK_CODE / "gpu_lock.py"),
                    ("baseline dump (S2 source, E: root of r8_battery_patch.ARTIFACT_ROOTS)", Path("E:/Projects/TanitAD-artifacts/refcv5cmp/out/refcv4b_devbox_dump/manifest.json"))):
        chk(p, what)
    for k, v in pins().items():
        if k.endswith(("CODE", "HOLD", "OPS", "TREE")):
            chk(v, f"pin {k}")
    return miss


def make_gate(arm: str, O: Path, st: Status) -> None:
    run = O / "run"
    (O / "logs").mkdir(parents=True, exist_ok=True)
    run.mkdir(parents=True, exist_ok=True)
    cfg = run / "config.json"
    if not cfg.exists():
        cfg.write_bytes((D1 / "config.json").read_bytes())
    if (run / "model_ema.pt").exists() and (O / "gate_ckpt.json").exists():
        st.ev("GATE-COPY-EXISTS", f"{arm} {run / 'model_ema.pt'} (kept from an earlier start; sidecar present)")
        return
    if (run / "model_ema.pt").exists():
        raise Abort(f"{arm}: {run / 'model_ema.pt'} exists without gate_ckpt.json (a partial copy): MM decides, never reused")
    env = renv(extra_cpu=True)
    cmd = [PY, "-X", "utf8", fwd(MAKE_GATE), "--src", fwd(D1 / "model_ema.pt"), "--out", fwd(run / "model_ema.pt"), "--key", KEY, "--value", VALUES[arm],
           "--expect-old", GL_OLD, "--sidecar", fwd(O / "gate_ckpt.json")]
    rc = run_gated(cmd, env, O / "logs/make_gate.out", O / "logs/make_gate.err", CWD, st, f"make_gate {arm}")
    if rc != 0 or not (run / "model_ema.pt").exists():
        raise Abort(f"{arm}: make_gate_ckpt refused rc={rc} (read {O / 'logs/make_gate.err'})")
    st.ev("GATE-COPY", f"{arm} value={VALUES[arm]} sha256 in {O / 'gate_ckpt.json'}")


def memgate_precheck(st: Status, max_wait_s: float = 4 * 3600) -> None:
    """Wait (outside the GPU lock) until commit free clears the floor, so the lock is never held across a memgate wait."""
    t0 = time.time()
    while subprocess.run(memgate_cmd(["true"]), stdin=subprocess.DEVNULL, capture_output=True).returncode != 0:
        if time.time() - t0 > max_wait_s:
            raise Abort("MEMGATE pre-check: commit free stayed below the floor")
        st.ev("MEMGATE-WAIT", "pre-lock")
        time.sleep(120)


def roll_arm(arm: str, O: Path, st: Status, tag: str, extra: list, seeds: str = "0,1") -> float:
    sys.path.insert(0, fwd(GPU_LOCK_CODE))
    import gpu_lock                                         # the dev-box lock (O_EXCL create; never breaks a foreign lock)
    job = f"navgate-b-{arm}" + ("-smoke" if tag != TAG else "")
    memgate_precheck(st)
    st.ev("LOCK-WAIT", f"{gpu_lock.LOCK} job={job} <= {LOCK_MAX_WAIT_S}s")
    lk = gpu_lock.acquire(job, os.getpid(), LOCK_MAX_WAIT_S, poll_s=60, log=lambda *a, **k: None)
    (O / "logs").mkdir(parents=True, exist_ok=True)
    (O / "logs/lock_acquire.json").write_text(json.dumps(lk, indent=1, default=str), encoding="utf-8")
    if not lk.get("ok"):
        raise Abort(f"LOCK-TIMEOUT {job}: holder {lk.get('holder')}; nothing was run")
    t0 = time.time()
    try:
        st.ev("LOCK-TAKEN", f"{job} waited {lk.get('waited_s')} s")
        st.ev("ROLL-START", f"{arm} ckpt {O / 'run/model_ema.pt'} tag {tag}")
        cmd = [PY, "-X", "utf8", fwd(OPS / "run_battery_r9_e2.py"), "--ckpt", fwd(O / "run/model_ema.pt"), "--config", fwd(O / "run/config.json"),
               "--no-g0", "--no-baselines", "--tag", tag, "--infer-seeds", seeds, "--lock-held", "--out-root", fwd(O), *extra]      # == r9e2_roll.sh roll_arm (194-195)
        rc = run_gated(cmd, renv(), O / "logs/roll.out", O / "logs/roll.err", CWD, st, f"roll {arm}")
        wall = time.time() - t0
        e = O / tag
        if not (e / "r9e2_dev_filter.json").is_file():
            raise Abort(f"ROLL-FAILED {arm} rc={rc}: no r9e2_dev_filter.json (read {O / 'logs/roll.err'})")
        for s in seeds.split(","):
            if not ((e / f"dump_s{s}/manifest.json").is_file() and (e / f"windows_s{s}.json").is_file()):
                raise Abort(f"ROLL-FAILED {arm} rc={rc}: seed {s} dump manifest / windows missing (read {O / 'logs/roll.err'})")
        st.ev("ROLL-DONE", f"{arm} rc={rc} wall {wall:.0f} s {e}")
        return wall
    finally:
        r = gpu_lock.release(job, os.getpid())
        st.ev("LOCK-RELEASED", f"{job} {json.dumps(r, default=str)[:200]}")


def dump_keys(d: Path) -> dict:
    import numpy as np
    out = {"manifest_keys": None, "ep_keys": None, "decisions_keys": None, "extras_keys": None}
    m = json.loads((d / "manifest.json").read_text(encoding="utf-8"))
    out["manifest_keys"] = sorted(m)
    out["episode_entry_keys"] = sorted(m["episodes"][0]) if m.get("episodes") else None
    f0 = sorted(d.glob("ep*.npz"))
    if f0:
        with np.load(f0[0]) as z:
            out["ep_keys"] = sorted(z.files)
    dd = sorted((d / "decisions").glob("ep*.npz")) if (d / "decisions").is_dir() else []
    if dd:
        with np.load(dd[0]) as z:
            out["decisions_keys"] = sorted(z.files)
    ex = d / "refcv6_extras.npz"
    if ex.is_file():
        with np.load(ex) as z:
            out["extras_keys"] = sorted(z.files)
    return out


def smoke(st: Status) -> int:
    O = SMOKE / "GL"
    arm = "GL"
    make_gate(arm, O, st)
    tag = "E2_SMOKE_pf"
    wall = roll_arm(arm, O, st, tag, ["--max-clips", "1"])
    e = O / tag
    rep = {"arm": arm, "tag": tag, "wall_s_both_seeds_one_clip": round(wall, 1), "restricted": "--max-clips 1 (the DEV filter ran on the full set first; then the parent cut to 1 clip)"}
    w0 = json.loads((e / "windows_s0.json").read_text(encoding="utf-8"))
    rep["n_clips"], rep["n_windows"] = len(w0), sum(len(v) for v in w0.values())
    for s in (0, 1):
        r = json.loads((e / f"roll_s{s}.json").read_text(encoding="utf-8")) if (e / f"roll_s{s}.json").is_file() else {}
        rep[f"roll_s{s}_keys"] = sorted(r)[:40]
    ref, got = {}, {}
    for s in (0, 1):
        ref[s], got[s] = dump_keys(REF_D1_DUMP / f"dump_s{s}"), dump_keys(e / f"dump_s{s}")
        rep[f"keys_equal_s{s}"] = {k: (ref[s][k] == got[s][k]) for k in ref[s] if ref[s][k] is not None}
        rep[f"keys_ref_only_s{s}"] = {k: sorted(set(ref[s][k] or []) - set(got[s][k] or [])) for k in ref[s] if ref[s][k] and isinstance(ref[s][k], list)}
        rep[f"keys_new_only_s{s}"] = {k: sorted(set(got[s][k] or []) - set(ref[s][k] or [])) for k in ref[s] if ref[s][k] and isinstance(ref[s][k], list)}
    rep["keys_match_all"] = all(all(v.values()) for v in (rep["keys_equal_s0"], rep["keys_equal_s1"]))
    (SMOKE / "smoke_report.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    st.ev("SMOKE-DONE", f"wall {wall:.0f} s for {rep['n_clips']} clip / {rep['n_windows']} windows; keys_match_all={rep['keys_match_all']} -> {SMOKE / 'smoke_report.json'}")
    return 0


def post(arms: list, st: Status) -> None:
    """families + distance keeping per non-GL arm vs GL, seeds 0,1 (r9e2_roll.sh 264-273 with GL as the paired base)."""
    env = renv(extra_cpu=True)
    for a in arms:
        if a == "GL":
            continue
        O = NB / a
        (O / "read").mkdir(parents=True, exist_ok=True)
        for s in (0, 1):
            fam = O / "read" / f"families_s{s}.json"
            c1 = [PY, "-X", "utf8", fwd(TREE / "stack/scripts/r9_e2_families.py"), "--mode", "families", "--a-dump", fwd(O / TAG / f"dump_s{s}"),
                  "--b-dump", fwd(NB / "GL" / TAG / f"dump_s{s}"), "--dev-split", fwd(SPLIT), "--out", fwd(fam)]
            run_gated(c1, env, O / "logs" / f"families_s{s}.out", O / "logs" / f"families_s{s}.err", CWD, st, f"families {a} s{s}")
            if not fam.is_file() or fam.stat().st_size == 0:
                raise Abort(f"FAMILIES {a} seed {s} (read {O / 'logs' / f'families_s{s}.err'})")
            c2 = [PY, "-X", "utf8", fwd(TREE / "stack/scripts/r9_e2_distkeep.py"), "--a-dump", fwd(O / TAG / f"dump_s{s}"), "--b-dump", fwd(NB / "GL" / TAG / f"dump_s{s}"),
                  "--dev-split", fwd(SPLIT), "--lead-block", fwd(LEAD), "--out", fwd(O / "read" / f"distkeep_s{s}.json"), "--merge-into", fwd(fam)]
            rc = run_gated(c2, env, O / "logs" / f"distkeep_s{s}.out", O / "logs" / f"distkeep_s{s}.err", CWD, st, f"distkeep {a} s{s}")
            if rc != 0:
                raise Abort(f"DISTKEEP {a} seed {s} rc={rc}")
            st.ev("POST-DONE", f"{a} seed {s} {fam}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--arms", default=" ".join(ORDER))
    ap.add_argument("--no-post", action="store_true")
    a = ap.parse_args()
    arms = a.arms.split()
    bad = [x for x in arms if x not in VALUES]
    if bad or "GL" not in arms:
        print(f"[stageb] refusing: unknown arms {bad} or GL (the paired base) not among {arms}", file=sys.stderr)
        return 4
    arms = [x for x in ORDER if x in arms]
    st = Status(NB / "ROLL_STATUS.txt" if not a.smoke else SMOKE / "ROLL_STATUS.txt", a.dry)
    miss = check_inputs(a.dry, arms, st)
    if a.dry:
        print(f"[dry] arms {arms}; roll argv per arm: {' '.join(memgate_cmd([PY, '-X', 'utf8', fwd(OPS / 'run_battery_r9_e2.py'), '--ckpt', '<arm>/run/model_ema.pt', '--config', '<arm>/run/config.json', '--no-g0', '--no-baselines', '--tag', TAG, '--infer-seeds', '0,1', '--lock-held', '--out-root', '<arm>']))}")
        for k, v in pins().items():
            print(f"[dry] env {k}={v}")
        print(f"[dry] PYTHONPATH={renv()['PYTHONPATH']}")
        for x in arms:
            print(f"[dry] arm {x} gate={VALUES[x]} out={NB / x} {'COMPLETE: skipped' if complete(NB / x) else ('PARTIAL: would REFUSE' if (NB / x / TAG).exists() else 'to roll')}")
        print(f"[stageb] DRY SUMMARY missing={miss}")
        return 0 if miss == 0 else 5
    if miss:
        print(f"[stageb] {miss} input(s) missing: refusing", file=sys.stderr)
        return 5
    try:
        if a.smoke:
            return smoke(st)
        NB.mkdir(parents=True, exist_ok=True)
        st.ev("START", f"arms={arms} tree={TREE} d1={D1}")
        for x in arms:
            O = NB / x
            if complete(O):
                st.ev("ROLL-SKIP", f"{x} complete")
                continue
            if (O / TAG).exists():
                raise Abort(f"PARTIAL {O / TAG} exists but is incomplete: MM decides (never rolled into)")
            make_gate(x, O, st)
            roll_arm(x, O, st, TAG, [])
        if not a.no_post:
            post(arms, st)
        (NB.parent / "NAVGATE_B_DEV.done").write_text(json.dumps({"done": time.strftime("%FT%T"), "arms": arms, "post": not a.no_post,
                                                                 "next": "MM scores with e2_strategic_navcomp.py --ref GL (C3 REF-REF = 0.0 first)"}, indent=1), encoding="utf-8")
        st.ev("DONE", f"arms={arms} out={NB}")
        return 0
    except Abort as e:
        st.ev("ABORTED", str(e))
        (NB.parent / "NAVGATE_B_DEV.ABORTED").write_text(f"{time.strftime('%FT%T')} {e}\n", encoding="utf-8")
        return 3


if __name__ == "__main__":
    sys.exit(main())
