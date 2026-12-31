"""box2_chain_add175.py -- card ADD175 on box 2: a RESUMABLE chain, written, NOT launched (the coordinator launches, on the PI's go).

Two layers in one file, both resumable by DONE-FILES (a step's done file is written only when its command returned 0 and its expected output exists) and both ending in
STOP.txt on any failure (the chain never continues past a failed step; fix, delete STOP.txt, rerun: finished steps are skipped).

  python box2_chain_add175.py home   [--dry-run]   HOME side (dev box): (1) take C:/Users/Admin/box2_ship/BOX2_BUSY.txt with noclobber; (2) frames: build with the production
                                                   builder if absent, pack slim, ship; ship the code bundle; launch the box-2 layer detached; poll by script; pull; (7) release.
  python box2_chain_add175.py box2                  BOX-2 side (runs inside D:/tanitad/encdist, launched by the home layer through launch.ps1): (3) rows + i0 + i1 on real frames,
                                                   r1/r2 self-check; (4) the 50-step smoke and the projection against 8 GPU-h (STOP if over); (5) E1_s0, EP_s0, E1_s1, realised GPU time
                                                   checked before each; (6) the 4 re-encodes. Done files: D:/tanitad/encdist/done/<step>.done ; failure: D:/tanitad/encdist/STOP.txt
Everything on box 2 stays inside D:\\tanitad\\ (D:/tanitad/encdist). The reads run home-side afterwards (encdist_read.py).
"""
import argparse, hashlib, json, os, subprocess, sys, time
sys.dont_write_bytecode = True

BS = chr(92)
R = "D:/tanitad/encdist"                    # box-2 root of this card
CODE, WORK, RUN, DONE, LOGS = f"{R}/code", f"{R}/work", f"{R}/run", f"{R}/done", f"{R}/logs"
FR_TRAIN, FR_READ = f"{R}/frames/train", f"{R}/frames/read"
CACHE = "D:/tanitad/cache_full/train"
BUDGET_H = 8.0
ARMS = (("E1", 0), ("EP", 0), ("E1", 1), ("E1", 2))   # train order; ("E1", 2) = note ADD175_N1 (81cd8f61), added after row 253
ENV = {"PYTHONPATH": ";".join([CODE, f"{CODE}/src"]), "PYTHONIOENCODING": "utf-8"}

# ----------------------------------------------------------------------------------------------------------- BOX-2 layer
def stamp():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def stop(msg):
    open(f"{R}/STOP.txt", "a").write(f"{stamp()} {msg}\n"); print(f"ZZENCDIST-STOP {msg}", flush=True); sys.exit(9)


def done(step):
    return os.path.exists(f"{DONE}/{step}.done")


def mark(step, note=""):
    os.makedirs(DONE, exist_ok=True); open(f"{DONE}/{step}.done", "w").write(f"{stamp()} {note}\n")


def run(step, argv, expect=(), gpu=False):
    """Run one step as a subprocess (python -I, this interpreter), log to logs/<step>.log, require rc 0 and every ``expect`` path; then write the done file.
    gpu=True: the wall time is added to run/gpu_budget.json (the 8 GPU-h stop is checked BEFORE the step)."""
    if done(step):
        print(f"{stamp()} skip {step} (done)", flush=True); return
    if os.path.exists(f"{R}/STOP.txt"):
        sys.exit(9)
    if gpu:
        check_budget(step)
    os.makedirs(LOGS, exist_ok=True)
    t0 = time.time()
    with open(f"{LOGS}/{step}.log", "ab") as lg:
        rc = subprocess.call([sys.executable, "-I"] + argv, stdout=lg, stderr=subprocess.STDOUT, env={**os.environ, **ENV}, cwd=CODE)
    if gpu:
        add_gpu(step, time.time() - t0)
    miss = [p for p in expect if not os.path.exists(p)]
    if rc != 0 or miss:
        stop(f"{step} rc={rc} missing={miss} (log {LOGS}/{step}.log)")
    mark(step, f"rc 0 {time.time() - t0:.0f}s"); print(f"{stamp()} {step} done {time.time() - t0:.0f}s", flush=True)


def gpu_used():
    p = f"{RUN}/gpu_budget_chain.json"
    return json.load(open(p))["seconds"] if os.path.exists(p) else 0.0


def add_gpu(step, s):
    p = f"{RUN}/gpu_budget_chain.json"
    d = json.load(open(p)) if os.path.exists(p) else {"seconds": 0.0, "steps": {}}
    d["seconds"] += s; d["steps"][step] = s
    os.makedirs(RUN, exist_ok=True); json.dump(d, open(p, "w"), indent=1)


def check_budget(step):
    used = gpu_used()
    if used > BUDGET_H * 3600:
        stop(f"realised GPU time {used / 3600:.2f} h exceeds the {BUDGET_H} h stop before {step}")


def box2():
    os.makedirs(RUN, exist_ok=True)
    if os.path.exists(f"{R}/STOP.txt"):
        print("STOP.txt present: fix and delete it to resume"); sys.exit(9)
    py = lambda s: f"{CODE}/{s}"
    sel, rows = f"{WORK}/S2_SEL.npz", f"{WORK}/TRAIN_ROWS.npz"
    # (0) frames, built ON BOX 2 (nothing is shipped from the dev box but the raw mp4 + timestamps of the clips train600-256 does not hold): per clip resumable,
    # slim files for the 1,200 training clips and the 304 read clips; D: free space guard 20 GB; own raw/v2ep deleted after the slim file is verified pixel-identical
    run("s0_frames_read", [py("encdist_s0_frames.py"), "--kind", "read", "--sel", sel, "--out", FR_READ])
    run("s0_frames_train", [py("encdist_s0_frames.py"), "--kind", "train", "--rows", rows, "--out", FR_TRAIN])
    # (3a) the read rows' EGO / labels exactly as ADD173 stage 2 built them (kM2, kE2), then the cached DEP2 files are removed (own temp, re-creatable from the cache)
    run("s3a_rows", [py("encdist_rows.py"), "--s2-dir", f"{CODE}/add173", "--work", WORK, "--cache-root", CACHE], expect=[f"{WORK}/PULL2.json", f"{WORK}/ROWS2_MID.npz"])
    for f in ("DEP2_MID.f16", "DEP2_FAR.f16", "DEP_REPRO.f16"):          # the cached-token copies s2_box2.build() writes: not needed any more (the cache is the source); literal paths, logged
        p = f"{WORK}/{f}"
        if os.path.exists(p):
            sz = os.path.getsize(p); os.remove(p); print(f"{stamp()} deleted {p} ({sz} B)", flush=True)
    # (3b) i0 + i1 on real frames: E0 = B zero, same device as the cache (max abs exactly 0.0)
    run("s3b_i0_i1", [py("encdist_reencode.py"), "--arm", "E0", "--sel", sel, "--frames-dir", FR_READ, "--out", f"{RUN}/tokens/E0", "--cache-root", CACHE, "--same-device",
                      "--i1", "--device", "cuda"], expect=[f"{RUN}/tokens/E0/reencode.json", f"{RUN}/tokens/E0/i1.json"], gpu=True)
    for n, f in (("i0", f"{RUN}/tokens/E0/reencode.json"), ("i1", f"{RUN}/tokens/E0/i1.json")):
        j = json.load(open(f)); ok = j["i0"]["PASS"] if n == "i0" else j["PASS"]
        if not ok:
            stop(f"{n} FAIL: every name is withheld as -ROUTE; the frame route is fixed first ({f})")
    # (3c) r1 / r2 on the real encoder (10 steps, lr-0 control, loss weight 0)
    run("s3c_selfcheck", [py("encdist_train.py"), "--selfcheck", "--rows", rows, "--frames-dir", FR_TRAIN, "--out", f"{RUN}/selfcheck"], expect=[f"{RUN}/selfcheck/selfcheck_r1r2.json"], gpu=True)
    j = json.load(open(f"{RUN}/selfcheck/selfcheck_r1r2.json"))
    if not (j["r1"]["PASS"] and j["r2"]["PASS"]):
        stop(f"r1/r2 FAIL: {json.dumps({k: v['PASS'] for k, v in j.items()})}")
    # (4) smoke + projection
    run("s4_smoke", [py("encdist_train.py"), "--smoke", "--rows", rows, "--frames-dir", FR_TRAIN, "--out", f"{RUN}/smoke", "--no-grad-ckpt"], expect=[f"{RUN}/smoke/smoke_report.json"], gpu=True)
    sm = json.load(open(f"{RUN}/smoke/smoke_report.json"))
    if not sm["within_8_gpu_h"]:
        stop(f"PROJECTION OVER: {sm['verdict']} -- report to the PI (s/step {sm['step_s_median']:.2f}, projected {sm['total_h_projected']:.2f} GPU-h)")
    # (5) E0 identity state, then E1_s0, EP_s0, E1_s1 (encdist_train's own budget gate also checks realised + projected before each arm)
    run("s5_E0", [py("encdist_train.py"), "--arm", "E0", "--seed", "0", "--rows", rows, "--frames-dir", FR_TRAIN, "--out", f"{RUN}/E0_s0"], expect=[f"{RUN}/E0_s0/lora_head_E0_s0.pt"])
    left = len(ARMS)
    for arm, seed in ARMS:
        tag = f"{arm}_s{seed}"
        run(f"s5_{tag}", [py("encdist_train.py"), "--arm", arm, "--seed", str(seed), "--rows", rows, "--frames-dir", FR_TRAIN, "--out", f"{RUN}/{tag}", "--no-grad-ckpt", "--arms-left", str(left),
                          "--resume"], expect=[f"{RUN}/{tag}/train_result.json"], gpu=True)
        left -= 1
    # (6) the re-encodes of the three trained arms (E0's came with i0)
    for arm, seed in ARMS:
        tag = f"{arm}_s{seed}"
        run(f"s6_reencode_{tag}", [py("encdist_reencode.py"), "--arm", tag, "--lora", f"{RUN}/{tag}/lora_head_{tag}.pt", "--sel", sel, "--frames-dir", FR_READ,
                                   "--out", f"{RUN}/tokens/{tag}", "--cache-root", CACHE, "--same-device", "--device", "cuda"], expect=[f"{RUN}/tokens/{tag}/reencode.json"], gpu=True)
    mark("ALL"); print(f"{stamp()} ZZENCDIST-DONE gpu_h {gpu_used() / 3600:.2f}", flush=True)


# ----------------------------------------------------------------------------------------------------------- HOME layer
LOCK = "C:/Users/Admin/box2_ship/BOX2_BUSY.txt"
HOME = "F:/TanitAD-scratch/v8proof/encdist"
LOC = "C:/Users/Admin/wua_work/add175"
SSHQ = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=20"]


def sh(cmd, dry, timeout=3600):
    print("+", cmd if isinstance(cmd, str) else " ".join(cmd), flush=True)
    if dry:
        return 0, ""
    p = subprocess.run(cmd, shell=isinstance(cmd, str), capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout)
    return p.returncode, (p.stdout or "") + (p.stderr or "")


def home(dry, nopoll=False):
    os.makedirs(f"{LOC}/done", exist_ok=True)
    hd = lambda s: os.path.exists(f"{LOC}/done/{s}.done")
    hm = lambda s: None if dry else open(f"{LOC}/done/{s}.done", "w").write(stamp())
    hstop = lambda m: (open(f"{LOC}/STOP.txt", "a").write(f"{stamp()} {m}\n"), print("ZZENCDIST-HOME-STOP", m), sys.exit(9))
    if os.path.exists(f"{LOC}/STOP.txt"):
        print("home STOP.txt present"); sys.exit(9)
    r = lambda c, t=600: sh(["ssh"] + SSHQ + ["tanitad-box2", c], dry, t)
    # (1) the lock, noclobber
    if not hd("h1_lock") and not dry:
        try:
            with open(LOCK, "x") as f:
                f.write(f"v8proof fork card ADD175 (encoder LoRA distance loss, GPU, <= 8 GPU-h) since {stamp()}. Do NOT launch box 2 jobs while this file exists.\n")
        except FileExistsError:
            hstop("BOX2_BUSY.txt exists: another job holds box 2 (wait; never share)")
        hm("h1_lock")
    # code bundle (encdist/*.py, src/, ADD173 tools incl. s2_box2.py, pyt side folder, work/S2_SEL.npz TRAIN_ROWS.npz manifest.jsonl ROWS_POOL.npz, refs/) -- built by BUILD_ADD175.md step B
    if not hd("h2_bundle"):
        tar = f"{LOC}/encdist.tar"
        if not os.path.exists(tar) and not dry:
            hstop(f"no bundle {tar}: build it with BUILD_ADD175.md step B")
        r("powershell -NoProfile -Command \"New-Item -ItemType Directory -Force D:/tanitad/encdist | Out-Null\"")
        sh(f"scp -q {tar} tanitad-box2:D:/tanitad/encdist/encdist.tar", dry, 3600)
        md5 = hashlib.md5(open(tar, "rb").read()).hexdigest() if not dry else "x"
        rc, out = r("powershell -NoProfile -Command \"(Get-FileHash -Algorithm MD5 D:/tanitad/encdist/encdist.tar).Hash.ToLower()\"")
        if not dry and md5 not in out:
            hstop(f"bundle md5 {md5} not in {out!r}")
        r(f"cmd /c \"cd /d D:{BS}tanitad{BS}encdist && tar -xf encdist.tar\"")
        hm("h2_bundle")
    # launch the box-2 layer detached (safe mode), poll by script, never by model turns
    cmd = BS.join(["D:", "tanitad", "encdist", "chain.cmd"])
    lines = ["@echo off", "setlocal EnableDelayedExpansion", "call D:" + BS + "tanitad" + BS + "env.cmd", "cd /d D:" + BS + "tanitad" + BS + "encdist" + BS + "code",
             '%RUNSAFE% "%PY%" -I D:' + BS + "tanitad" + BS + "encdist" + BS + "code" + BS + "box2_chain_add175.py box2", "echo ZZCHAIN-RC !ERRORLEVEL!"]
    if not dry:
        open(f"{LOC}/chain.cmd", "wb").write(("\r\n".join(lines) + "\r\n").encode())
    sh(f"scp -q {LOC}/chain.cmd tanitad-box2:D:/tanitad/encdist/chain.cmd", dry)
    rc, boot0 = r("powershell -NoProfile -Command \"(Get-CimInstance Win32_OperatingSystem).LastBootUpTime.ToString('o')\"")
    r(f"powershell -NoProfile -File D:{BS}tanitad{BS}launch.ps1 -Job {cmd} -Log D:{BS}tanitad{BS}encdist{BS}logs{BS}chain.log")
    # (2, AFTER the launch: box-2 s0 starts with the read clips packed in place and waits for these) frames are built ON BOX 2 (box-2 step s0_frames). Home ships only the raw mp4 + timestamps of the clips box 2's train600-256 does not hold (MISSING_FRAMES.txt, the
    # list the coordinator measured against box 2's directory), byte-identical to the corpus (the box-2 step checks every mp4 sha256 against the uploader's ledger), in batches, resumable by size.
    if not hd("h2_stage_in"):
        mir = "C:/Users/Admin/tanitad-data/physicalai/camera/camera_front_wide_120fov"
        miss = open(f"{HOME}/out/MISSING_FRAMES.txt").read().split()
        r("powershell -NoProfile -Command \"New-Item -ItemType Directory -Force D:/tanitad/encdist/stage_in | Out-Null\"")
        have = {}
        _, out = r("powershell -NoProfile -Command \"(Get-ChildItem D:/tanitad/encdist/stage_in).Name\"", 300)
        for ln in out.splitlines():
            ln = ln.strip()
            if ln.endswith(".mp4") or ln.endswith(".parquet"):
                have[ln] = 1
        todo = [c for c in miss if not (f"{c}.mp4" in have and f"{c}.timestamps.parquet" in have)]   # a clip already built on box 2 has its raw deleted: the box-2 step skips it by done file
        done_c = set(os.listdir(f"{LOC}/shipped")) if os.path.isdir(f"{LOC}/shipped") else set()
        todo = [c for c in todo if c not in done_c]
        os.makedirs(f"{LOC}/shipped", exist_ok=True)
        print(f"stage_in: {len(miss)} clips, {len(todo)} to ship", flush=True)
        for i in range(0, len(todo), 25):
            ch = todo[i:i + 25]
            files = " ".join(f"{mir}/{c}.timestamps.parquet {mir}/{c}.mp4" for c in ch)   # parquet first: the mp4 (size-checked by box 2) arrives last
            rc, _ = sh(f"scp -q -o BatchMode=yes {files} tanitad-box2:D:/tanitad/encdist/stage_in/", dry, 3600)
            if rc:
                hstop(f"ship stage_in batch {i}")
            for c in ch:
                if not dry:
                    open(f"{LOC}/shipped/{c}", "w").write("")
        r("powershell -NoProfile -Command \"Set-Content -Path D:/tanitad/encdist/stage_in/SHIP_DONE -Value shipped\"")
        hm("h2_stage_in")
    if nopoll:
        print("launched; polling is the watcher's job (watch_add175.sh); finish with: box2_chain_add175.py finish"); return
    state = "TIMEOUT"
    for _ in range(0 if dry else 12 * 60):          # 12 h of 60 s polls
        time.sleep(60)
        _, out = r("powershell -NoProfile -Command \"Test-Path D:/tanitad/encdist/STOP.txt; Test-Path D:/tanitad/encdist/done/ALL.done; Get-Content D:/tanitad/encdist/logs/chain.log -Tail 1\"", 120)
        if out.split()[:1] == ["True"]:
            state = "STOP"; break
        if out.split()[1:2] == ["True"]:
            state = "DONE"; break
        _, boot = r("powershell -NoProfile -Command \"(Get-CimInstance Win32_OperatingSystem).LastBootUpTime.ToString('o')\"", 120)
        if boot.strip() and boot0.strip() and boot.strip() != boot0.strip():
            state = "REBOOT"; break
    print("state", state)
    finish(state, dry)


def finish(state, dry):
    r = lambda c, t=600: sh(["ssh"] + SSHQ + ["tanitad-box2", c], dry, t)
    if state == "MANUAL":
        _, o = r("powershell -NoProfile -Command \"Test-Path D:/tanitad/encdist/done/ALL.done\"", 120)
        state = "DONE" if o.split()[:1] == ["True"] else "PARTIAL"
    print("state", state)
    # pull (small things always; tokens only on DONE), then release the lock
    os.makedirs(f"{LOC}/pull", exist_ok=True)
    for rel in ("STOP.txt", "logs", "run/smoke", "run/selfcheck", "run/gpu_budget_chain.json", "run/tokens/E0/reencode.json", "run/tokens/E0/i1.json", "work/PULL2.json",
                "work/ROWS2_MID.npz", "work/ROWS2_FAR.npz", "work/LAB2_MID.npz", "work/LAB2_FAR.npz"):
        sh(f"scp -q -r tanitad-box2:D:/tanitad/encdist/{rel} {LOC}/pull/", dry, 1800)
    if state == "DONE":
        sh(f"scp -q -r tanitad-box2:D:/tanitad/encdist/run {LOC}/pull/run_all", dry, 14400)   # tokens (4 arms, ~2 GB each as float16) + LoRA/head files
    if not dry:
        os.replace(LOCK, f"C:/Users/Admin/box2_ship/BOX2_BUSY.add175_encdist_queue-end_{time.strftime('%Y%m%d_%H%M%S', time.gmtime())}.txt")
    print("released; deletion of D:/tanitad/encdist is a separate step AFTER md5-verifying the pull (BUILD_ADD175.md step F)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("layer", choices=("home", "box2", "finish")); ap.add_argument("--dry-run", action="store_true"); ap.add_argument("--no-poll", action="store_true")
    a = ap.parse_args()
    {"box2": lambda: box2(), "home": lambda: home(a.dry_run, a.no_poll), "finish": lambda: finish("MANUAL", a.dry_run)}[a.layer]()
