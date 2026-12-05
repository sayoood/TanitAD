"""post_bank_seq.py ROOT -- lever 3's post-bank gate sequence, one step at a time, stopping at the first failure (MM 2026-11-29).
 1. The card's batch-64 GPU smoke on D3K_s0 (PREREG_V8F_LEVER3_V2 section 3 item 6), via smoke_guarded.py --script l3_gpu_step_smoke.py.
    FIT = guard status PASS and peak_reserved_mib <= free_before_mib. Windows can spill VRAM into system memory instead of raising OOM,
    so rc 0 alone is not a fit. Not FIT -> STOP: the card sends it to the PI and the batch is not changed. The model, batch and data are
    the same in all four arms (only the bank and the step budget differ), so one fit answers for all four.
    MEASURED 2026-11-29 05:12Z: the trainer took ~9.3 GiB of free commit in its first 108 s, so the start bar is --step-start-gib (11.5).
 2. Gate selfchecks for D9K_s0, D3K_s1 and D9K_s1 (smoke_guarded.py --sc-dir ROOT/runs/ARM/selfcheck). Each must PASS on every field.
 3. l3_chk.py mint ARM for the four arms, each started only when free commit >= --mint-gib (C-MERGE rebuilds the v9 union).
    Each must exit 0 and leave ROOT/runs/ARM/gate/gate_gatetok.json; the gate checker mints it, never this script.
 4. kit/launch_chain_wmi.py: the chain re-checks every token at its own gate step and runs the arms one at a time under the GPU lock.
Record: ROOT/POST_BANK_SEQ.json; final status also in ROOT/POST_BANK_SEQ.done (the file a waiter watches)."""
import argparse, ctypes, json, os, subprocess, sys, time

KIT = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
PY = "C:/Users/Admin/venvs/tanitad/Scripts/python.exe"
ARMS = ["D3K_s0", "D9K_s0", "D3K_s1", "D9K_s1"]


class MS(ctypes.Structure):
    _fields_ = [("l", ctypes.c_ulong), ("load", ctypes.c_ulong), ("tp", ctypes.c_ulonglong), ("ap", ctypes.c_ulonglong), ("tpf", ctypes.c_ulonglong),
                ("apf", ctypes.c_ulonglong), ("tv", ctypes.c_ulonglong), ("av", ctypes.c_ulonglong), ("ae", ctypes.c_ulonglong)]


def free_commit_gib():
    m = MS(); m.l = ctypes.sizeof(MS)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m.apf / 2**30


def now():
    return time.strftime("%FT%TZ", time.gmtime())


ap = argparse.ArgumentParser()
ap.add_argument("root")
ap.add_argument("--step-start-gib", type=float, default=11.5)
ap.add_argument("--sc-start-gib", type=float, default=7.0)
ap.add_argument("--kill-gib", type=float, default=1.5)
ap.add_argument("--mint-gib", type=float, default=10.0)
ap.add_argument("--mint-wait-s", type=int, default=12 * 3600)
ap.add_argument("--no-launch", action="store_true", help="stop after the mints")
a = ap.parse_args()
ROOT = a.root.replace("\\", "/")
REC = f"{ROOT}/POST_BANK_SEQ.json"
DONE = f"{ROOT}/POST_BANK_SEQ.done"
rec = {"root": ROOT, "start_utc": now(), "steps": []}
assert not os.path.exists(DONE), f"{DONE} exists: a previous sequence finished; move it aside first"


def dump():
    json.dump(rec, open(REC, "w"), indent=1)


def log(s):
    print(f"{now()} {s}", flush=True)


def finish(status):
    rec["status"] = status
    rec["end_utc"] = now()
    dump()
    open(DONE, "w").write(f"{now()} {status}\n")
    log(f"ZZ POST-BANK {status} ZZ")
    sys.exit(0 if status == "CHAIN_LAUNCHED" or status == "MINTED_NO_LAUNCH" else 1)


def guard(arm, extra):
    cmd = [PY, "-I", KIT + "/smoke_guarded.py", arm, ROOT] + extra
    log("run " + " ".join(cmd))
    rc = subprocess.run(cmd, stdin=subprocess.DEVNULL, cwd=KIT).returncode
    d = f"{ROOT}/runs/{arm}/gpu_smoke"
    g = json.load(open(f"{d}/SMOKE_GUARD.json")) if os.path.isfile(f"{d}/SMOKE_GUARD.json") else {}
    gs = json.load(open(f"{d}/GPU_SMOKE.json")) if os.path.isfile(f"{d}/GPU_SMOKE.json") else {}
    return rc, g, gs


# ---- 1. batch-64 GPU step smoke on D3K_s0
d0 = f"{ROOT}/runs/D3K_s0/gpu_smoke"
if os.path.isdir(d0):
    aside = f"{ROOT}/runs/D3K_s0/gpu_smoke_step_killed1"
    assert not os.path.exists(aside), aside
    os.rename(d0, aside)                                   # own record of the 05:12Z attempt that its memory guard stopped
    log(f"moved {d0} -> {aside}")
rc, g, gs = guard("D3K_s0", ["--script", "l3_gpu_step_smoke.py", "--timeout-s", "3600", "--start-gib", str(a.step_start_gib), "--kill-gib", str(a.kill_gib)])
keys = ("status", "free_before_mib", "total_mib", "peak_alloc_mib", "peak_reserved_mib", "wall_s", "rc", "message")
s1 = {"step": "gpu_step_smoke_D3K_s0", "guard_rc": rc, "guard_status": g.get("status"), **{k: gs.get(k) for k in keys}}
fit = g.get("status") == "PASS" and gs.get("status") == "PASS" and isinstance(gs.get("peak_reserved_mib"), int) and gs["peak_reserved_mib"] <= gs.get("free_before_mib", -1)
s1["fit_batch_64"] = fit
rec["steps"].append(s1); dump()
log(f"step smoke: {json.dumps(s1)}")
if not fit:
    finish("STOP_GPU_SMOKE " + str(gs.get("status") or g.get("status")))

# ---- 2. gate selfchecks for the other three arms
for arm in ARMS[1:]:
    sc = f"{ROOT}/runs/{arm}/selfcheck"
    rc, g, gs = guard(arm, ["--sc-dir", sc, "--timeout-s", "2700", "--start-gib", str(a.sc_start_gib), "--kill-gib", str(a.kill_gib)])
    r = gs.get("selfcheck_result") or {}
    ok = (g.get("status") == "PASS" and gs.get("status") == "PASS" and r.get("rc") == 0 and r.get("refused") is False and r.get("declared_vs_built") == "PASS"
          and r.get("dagger_probe_pass") is True and r.get("acc_probe_pass") is True and os.path.isfile(f"{sc}/selfcheck.json"))
    rec["steps"].append({"step": f"selfcheck_{arm}", "guard_rc": rc, "guard_status": g.get("status"), "status": gs.get("status"), "selfcheck_result": r, "pass": ok}); dump()
    log(f"selfcheck {arm}: {'PASS' if ok else 'FAIL'} {json.dumps(r)}")
    if not ok:
        finish(f"STOP_SELFCHECK {arm}")

# ---- 3. mint the four gate tokens with the gate checker
for arm in ARMS:
    tok = f"{ROOT}/runs/{arm}/gate/gate_gatetok.json"
    if os.path.isfile(tok):
        rec["steps"].append({"step": f"mint_{arm}", "skipped": "token exists"}); dump()
        continue
    t0 = time.time()
    while free_commit_gib() < a.mint_gib:
        if time.time() - t0 > a.mint_wait_s:
            finish(f"STOP_MINT_WAITED_OUT {arm}")
        time.sleep(60)
    fc = round(free_commit_gib(), 2)
    os.makedirs(f"{ROOT}/runs/{arm}", exist_ok=True)
    with open(f"{ROOT}/runs/{arm}/gate_mint.log", "a", encoding="utf-8") as fh:
        rc = subprocess.run([PY, "-I", KIT + "/l3_chk.py", "mint", arm, "--root", ROOT], stdin=subprocess.DEVNULL, stdout=fh, stderr=subprocess.STDOUT, cwd=KIT,
                            env=dict(os.environ, L3_ROOT=ROOT)).returncode
    ok = rc == 0 and os.path.isfile(tok)
    rec["steps"].append({"step": f"mint_{arm}", "rc": rc, "token": tok if ok else None, "start_free_commit_gib": fc, "wall_s": round(time.time() - t0, 1), "pass": ok}); dump()
    log(f"mint {arm}: rc {rc} token {os.path.isfile(tok)}")
    if not ok:
        finish(f"STOP_MINT {arm}")
if a.no_launch:
    finish("MINTED_NO_LAUNCH")

# ---- 4. relaunch the chain (it re-checks each token at its gate step)
p = subprocess.run([PY, "-I", KIT + "/launch_chain_wmi.py"], capture_output=True, text=True, encoding="utf-8", errors="replace", cwd=KIT)
rec["steps"].append({"step": "launch_chain", "rc": p.returncode, "out": p.stdout.strip()[-300:]}); dump()
finish("CHAIN_LAUNCHED" if p.returncode == 0 else "STOP_LAUNCH")
