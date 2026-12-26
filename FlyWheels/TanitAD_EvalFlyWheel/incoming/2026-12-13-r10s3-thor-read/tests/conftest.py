"""Locates this kit and the repo-shaped export; builds the FAKE THOR ROOT the guard tests run on: the kit assembled by code/kit3_layout.py with EVERY `/home/nvidia` path of every kit file re-pointed at a
temp dir, so the runners find (or miss) exactly the fake files a test puts there. Nothing here touches a real Thor path, GPU or network."""
import hashlib
import json
import os
import shutil
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
KIT = os.path.abspath(os.path.join(HERE, ".."))
INC = os.path.abspath(os.path.join(KIT, ".."))
REPO = os.path.abspath(os.path.join(KIT, "..", "..", "..", ".."))
R10 = os.path.join(INC, "2026-12-07-r10-arm-read")
BASH = os.environ.get("THOR_BASH") or ("C:/Program Files/Git/bin/bash.exe" if os.path.exists("C:/Program Files/Git/bin/bash.exe") else shutil.which("bash"))   # NEVER a bare `bash`: it can be WSL
PYEXE = sys.executable
sys.path.insert(0, os.path.join(KIT, "code"))
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import kit3_layout as L  # noqa: E402

STEP = 21837
COMMIT = "a1" * 20
C12 = COMMIT[:12]
COMMIT_F = "b2" * 20


def blob1(b):
    return hashlib.sha1(b"blob %d\0" % len(b) + b).hexdigest()


def wr(p, text="x\n"):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "wb") as f:
        f.write(text.encode("utf-8") if isinstance(text, str) else text)


def sub(path, old, new, n=1):
    s = open(path, "rb").read().decode("utf-8")
    assert s.count(old) == n, (path, old, s.count(old))
    open(path, "wb").write(s.replace(old, new).encode("utf-8"))


def summary_text(letter="h", seed=0, stop=STEP, steps=24956, **over):
    """summary.json as sup_refcv7.sh write_done_marker records a --stop-at-step run (json.dump indent=2): trainer's r10_stop carried, the zerograd record riding in."""
    d = {"done": True, "arm": f"nt-r10s3{letter}-s{seed}", "final_step": stop, "steps_requested": steps, "stop_at_step": stop,
         "r10_stop": {"schema": "r10_s3-1", "stopped_at_step": stop, "steps": steps, "lr_schedule_reads": "--steps (unchanged)", "complete": False},
         "out_dir": "/x", "gate_token": "tok",
         "zerograd_gate": {"status": "PASS", "reason": "", "gate_exit_code": 0, "final_step": stop, "steps_requested": steps, "allow": ["^a$"], "untrained": []},
         "written_utc": "2026-12-14T00:00:00Z", "note": "n"}
    d.update(over)
    return json.dumps(d, indent=2)


def config_text(argv_extra=None, stop=STEP, steps=24956):
    argv = ["--seed", "0", "--steps", str(steps), "--stop-at-step", str(stop), "--r10-tgp", "--uplink-grad", "on"] + (argv_extra or [])
    return json.dumps({"argv": argv, "n_params": 1}, indent=2)


def run_state(root, letter, seed, commit=COMMIT):
    R = root / "nv" / "r8ns"
    NTD, C = R / "nt", R / "code"
    run = NTD / "runs" / f"nt-r10s3{letter}-s{seed}"
    wr(str(run / "summary.json"), summary_text(letter, seed))
    wr(str(run / "config.json"), config_text())
    for f in ("zerograd_gate.json", "metrics.jsonl", f"ckpt_ema_{STEP}.pt", "ckpt_ema_18717.pt"):
        wr(str(run / f))
    wr(str(NTD / "runs.d" / f"nt-r10s3{letter}-s{seed}.env"), f"#!/bin/bash\nexport COMMIT={commit}\n")
    c12 = commit[:12]
    tree = C / f"tree_r10_r10s3{letter}_{c12}"
    ovr = "stack/ops/refcv8nt_eval_remap_thor.json"
    ovf = R / "nt" / "labels" / "x.json"
    wr(str(ovf), "{}\n")
    p = ovf.as_posix(); p = "/" + p[0].lower() + p[2:] if p[1:2] == ":" else p      # the override json holds ABSOLUTE paths (msys form on the dev box)
    ov = json.dumps({"--agent-join": p}, indent=1) + "\n"
    wr(str(tree / "TREE_COMMIT.txt"), f"{commit} test tree\n")
    wr(str(tree / ovr), ov)
    ri = tree / "FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-09-23-refcv6-standard-tests/navsim/raw/inputs"
    wr(str(ri / "road_plane_navhard_warmup_logs.json"))
    wr(str(ri / "speed_limits_navtest.json.gz"))
    batt = C / f"batt_r10_r10s3{letter}_{c12}"
    wr(str(batt / "r8_repoint.py"), "rp\n")
    wr(str(batt / "refcv8_eval_remap_devbox.json"), ov)
    wr(str(batt / "BATT_ORIGIN.txt"), "test\n")
    # the EQ-A1XC record of this arm's tree (a PASS) and the sealed-read artifacts of the arm
    wr(str(NTD / "thor_read" / f"r10s3{letter}_s{seed}" / "eq_a1xc" / "EQ_A1XC.json"), json.dumps({"verdict": "PASS", "tree_commit": commit}))


def full_state(root, commits=None):
    R = root / "nv" / "r8ns"
    NTD, N, C, X, NT = R / "nt", R / "navtrain", R / "code", R / "navtest_read", R / "navtest"
    commits = commits or {}
    for letter in "hf":
        run_state(root, letter, 0, commits.get((letter, 0), COMMIT))
        wr(str(NTD / f"AMENDMENT_ACK_THOR_R10S3{letter.upper()}_S0.txt"), "go (test)\n")
    wr(str(NTD / "AMENDMENT_ACK_THOR_R10S3MECH.txt"), "go (test)\n")
    wr(str(NTD / "AMENDMENT_ACK_THOR_R10S3SAMPLE.txt"), "go (test)\n")
    # the first kit's Thor A1X-C read (the comparator) and its SMOKE20 rows (EQ-A1XC)
    wr(str(NTD / "thor_read" / "a1xc" / "THOR_MARKERS.txt"), f"ZZNT_ALL_DONE chosen={STEP} backend=thor\n")
    for a in ("R8_LEGAL", "R8_LEGAL_s1"):
        wr(str(NTD / "thor_read" / "a1xc" / "navtest" / "xc_SMOKE20" / "bridge_navtest" / f"rows_{a}.jsonl"))
    wr(str(NTD / "runs" / "nt-a1x-cont-s0" / f"ckpt_ema_{STEP}.pt"))
    # navtest inputs of the launchers' preflight + the scorer chain
    wr(str(NT / "inputs" / "navtest_inputs.json.gz"))
    wr(str(NT / "frame_bank" / "index.json"))
    wr(str(X / "prep" / "G1_CHECK.json"), '{"verdict": "PASS", "facts": {"n_tokens_inputs": 12146}}\n')
    wr(str(X / "prep" / "smoke20_tokens.json"))
    for k in range(4):
        wr(str(X / "prep" / f"shard_k{k}of4.json"))
    wr(str(X / "controls" / "STOP_navtest.csv"))
    wr(str(C / "navtest_read" / "r8nt_score.py"))
    wr(str(C / "thor" / "r8ns_bridge_wrap.py"))
    wr(str(R.parent / "navsim-thor" / "code" / "thor" / "thor_pool.py"))
    wr(str(R.parent / "navsim-thor" / "code" / "thor" / "finalize_navtest_arm.py"))
    wr(str(R.parent / "venvs" / "navsim-cpu" / "bin" / "python"))
    wr(str(C / "navtest_read" / "score_navtest8_thor.py"))
    os.makedirs(NT / "nsexp" / "w3_navtest_v1", exist_ok=True)
    os.makedirs(NT / "nsdata" / "maps", exist_ok=True)
    os.makedirs(NT / "nsdata" / "openscene", exist_ok=True)
    wr(str(R / "ckpt" / "config.json"))
    # the sample read
    wr(str(N / "NAVTRAIN_SAMPLE_TOKENS.json"))
    wr(str(N / "inputs" / "navtrain_sample_inputs.json.gz"))
    wr(str(N / "frame_bank" / "index.json"))
    wr(str(C / "navtrain" / "navtrain_cache_score.py"))
    os.makedirs(N / "nsexp" / "r8sel_navtrain" / "metric_cache_navtrain_sample", exist_ok=True)
    wr(str(C / "batt" / "r8_repoint.py"), "rp\n")
    wr(str(C / "batt" / "refcv8_eval_remap_devbox.json"), "base\n")
    wr(str(C / "tree" / "taniteval" / "adapters" / "navsim_ci.py"))
    return {"R": R, "NTD": NTD}


PYSTUB = r"""#!/bin/bash
args="$*"
case "$args" in *r8ns_cuda_controls.py*) echo '{}' > "${@: -1}"; exit 0;; esac
case "$1" in -) exit ${STUB_POST:-0};; esac                      # `$PY - <dir> <n> <<PYEOF` post gates
case "$args" in *r10_s3_tgpseam.py*--check*) exit ${STUB_TGPCHK:-0};; esac
if [ "$1" = -c ]; then
  case "$2" in
    *"assert m.get('partial')"*) exit ${STUB_POST:-0};;
    *"len(json.load"*) echo 20; exit 0;;
    *K0_pass*) echo "${STUB_K0:-True}"; exit 0;;
    *KD_pass*) echo "${STUB_KD:-False}"; exit 0;;
    *acquire*) echo "${STUB_TOKEN:-tok123}"; exit 0;;
    *) exit 0;;
  esac
fi
case "$args" in *r10_reach.py*)
  while [ $# -gt 0 ]; do case $1 in --out) o=$2;; esac; shift; done
  mkdir -p "$(dirname "$o")"; echo "{\"verdict\": \"${STUB_REACH:-PASS}\"}" > "$o"; exit 0;; esac
exit 0
"""


def apply_mutation(kit, spec):
    """THOR_MUTATE=<dest file>:<line>:<k>[,<dest file>:<line>:<k>...] -- neutralise the k-th refusal site on that line of the FAKE kit copy (code/mutate_refusals.py defines a site; it becomes ).
    Several comma-separated specs delete several sites TOGETHER (used for a refusal that two checks reach: it is pinned iff deleting both goes RED)."""
    import mutate_refusals as M
    items = []
    for s in spec.split(","):
        f, ln, k = s.rsplit(":", 2)
        items.append((f, int(ln), int(k)))
    for f, ln, k in sorted(items, key=lambda x: (x[0], x[1], -x[2])):
        p = kit / f
        lines = open(p, "rb").read().decode("utf-8").split("\n")
        t = lines[ln - 1]
        m = M.sites(t)[k]
        lines[ln - 1] = t[:m.start()] + ":" + t[m.end():]
        open(p, "wb").write("\n".join(lines).encode("utf-8"))


def build_fake(tmp_path, commits=None, mutate=True):
    kit = tmp_path / "kit"
    L.assemble(INC, str(kit))
    nv = (tmp_path / "nv").as_posix()
    # the sealed texts the MM would place (consistent pairs)
    wr(str(kit / "s3" / "PREREG_R10S3.md"), "sealed card (test)\n")
    wr(str(kit / "s3" / "PREREG_R10S3.sha256.txt"), hashlib.sha256(b"sealed card (test)\n").hexdigest() + "  PREREG_R10S3.md\n")
    wr(str(kit / "xtac" / "PREREG_XTAC_AMENDMENT4.md"), "sealed a4 (test)\n")
    wr(str(kit / "xtac" / "PREREG_XTAC_AMENDMENT4.sha256.txt"), hashlib.sha256(b"sealed a4 (test)\n").hexdigest() + "  PREREG_XTAC_AMENDMENT4.md\n")
    wr(str(kit / "s3_pins.env"), "".join(f"S3_COMMIT_{l.upper()}{s}={(commits or {}).get((l, s), COMMIT if s == 0 else '')}\n" for l in "hf" for s in (0, 1)) + "S3_OVERRIDE_REL=\n")
    for fp in list(kit.rglob("*")):                          # every /home/nvidia path of every kit file -> the fake root
        if fp.is_file() and fp.suffix in (".sh", ".env", ".py"):
            s = fp.read_bytes().decode("utf-8")
            if "/home/nvidia" in s:
                fp.write_bytes(s.replace("/home/nvidia", nv).encode("utf-8"))
    sub(kit / "thor_common.sh", "pc_shim() {   # THOR:", "pc_shim() { return 0; }\npc_shim_real() {   # THOR:")   # the dev box has no apt python at /usr/bin/python3 (the real file is blob-pinned in test_s3_kit.py)
    sub(kit / "thor_prep3.sh", "tar -xzf \"$tar\" -C \"$tmp\"", "tar --force-local -xzf \"$tar\" -C \"$tmp\"")   # a drive-letter path is a remote host to msys tar; Thor paths have no colon
    root = tmp_path
    full_state(root, commits)
    wr(str(root / "pystub.sh"), PYSTUB)
    os.chmod(root / "pystub.sh", 0o755)
    sub(kit / "x2x3" / "x2x3_env.sh", "PY=" + nv + "/venvs/tanitad-train/bin/python", "PY=" + (root / "pystub.sh").as_posix())
    fb = root / "fakebin"
    wr(str(fb / "flock"), '#!/bin/bash\n[ "$1" = -n ] && exit 1\nshift 2\nexec "$@"\n')
    wr(str(fb / "nvidia-smi"), "#!/bin/bash\nexit 0\n")
    wr(str(fb / "df"), "#!/bin/bash\necho Avail\necho \" ${STUB_DF:-99}G\"\n")
    for f in ("flock", "nvidia-smi", "df"):
        os.chmod(fb / f, 0o755)
    msys = "/" + fb.as_posix()[0].lower() + fb.as_posix()[2:] if fb.as_posix()[1:2] == ":" else fb.as_posix()
    wr(str(root / "benv.sh"), 'export PATH="' + msys + ':$PATH"\n')
    (root / "proc").mkdir()
    mut = os.environ.get("THOR_MUTATE")
    if mut and mutate:
        apply_mutation(kit, mut)
    return root


@pytest.fixture
def fake(tmp_path):
    return build_fake(tmp_path)


@pytest.fixture
def fake_eqhf(tmp_path):
    """H and F of seed 0 launched from DIFFERENT commits (C-EQHF needs the re-roll)."""
    return build_fake(tmp_path, {("h", 0): COMMIT, ("f", 0): COMMIT_F})


def run(fake, script, *args, env_extra=None, timeout=240, drop=(), bounded=0):
    env = {k: v for k, v in os.environ.items() if k not in ("THOR_QUEUE_DRY", "NTD_OVERRIDE", "THOR_Q3_WAIT", "R10_ADMIT_STOPPED", "THOR_EQ", "THOR_SUB", "THOR_JOB", "THOR_TSEED", "THOR_MD5_STEP", *drop)}
    env.update(THOR_KIT=(fake / "kit").as_posix(), PROC_ROOT=(fake / "proc").as_posix(), BASH_ENV=(fake / "benv.sh").as_posix())
    env.update(env_extra or {})
    pre = ["C:/Program Files/Git/usr/bin/timeout.exe", "-k", "2", str(bounded)] if bounded else []
    return subprocess.run([*pre, BASH, (fake / "kit" / script).as_posix(), *args], capture_output=True, text=True, encoding="utf-8", errors="replace", env=env, timeout=timeout)


def refusals(out):
    return [x.split()[1] for x in out.splitlines() if x.startswith("DRY_WOULD_REFUSE ")]


def live_refusals(out):
    return [x.split()[0] for x in out.splitlines() if x.startswith("ZZREFUSE_")]


def P(fake, *rel):
    return fake.joinpath("nv", "r8ns", *rel)
