"""Tests of thor/thor_r10rl_stage0.sh on a FAKE Thor root.

The real bash script runs. Every absolute root is moved with an R10RLQ_* variable; `python`, `flock`, `nvidia-smi` and `df` are stubs
that print the real markers and write the real artifacts. The argv of every probe / inputs / reader call is parsed with the argparse of the
REAL scripts (stack/scripts/r10rl_probe.py, r10rl_inputs.py, r10rl_probe_read.py), not compared as text.
Nothing here touches Thor, a GPU or the network. Run: python -I -m pytest -p no:cacheprovider --basetemp=<dir> tests/
Environment: R10RLQ_REPO = a checkout holding stack/scripts (found by walking up, else the default below); R10RLQ_SCRIPT / R10RLQ_ENV = the
script / env file under test (the mutation tool points them at a broken copy).
"""
import argparse
import hashlib
import json
import os
import shlex
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
HERE = Path(__file__).resolve().parent
KIT = HERE.parent
SCRIPT = Path(os.environ.get("R10RLQ_SCRIPT") or KIT / "thor" / "thor_r10rl_stage0.sh")
ENVFILE = Path(os.environ.get("R10RLQ_ENV") or SCRIPT.parent / "thor_r10rl_env.sh")
BASH = os.environ.get("THOR_BASH") or shutil.which("bash")
COMMIT = "a0c572a4178d5fc75f46b27decca6e6030ccd5d8"
CARD_CK = "028659cc1ae4fc0ba351394547d7cf5a407fd47f4c0becb3242a2c2ab3a63d29"
CARD_CFG = "796fc41520e4f5d9e7a45e4599dd514dbfb143841ca3dd3aa007d03804d350b7"      # AMENDMENT 1: the bridge config
ARMED = ["sup_refcv7.sh", "refc_v3_train.py", "r10s3_wp10_chain.sh", "r10s3_hier_aux_chain.sh", "r10s3_e5_chain.sh", "thor_start_reads.sh",
         "thor_run_queue.sh", "thor_a1xc_nt.sh", "thor_r10_nt.sh", "thor_r10_eq.sh", "thor_navtest_read.sh", "thor_run_queue2.sh", "thor_xtac.sh",
         "thor_scrrw_dump.sh", "roll_scr.sh"]


def _find_repo():
    cands = [os.environ.get("R10RLQ_REPO", "")]
    for p in [HERE] + list(HERE.parents):
        cands.append(str(p))
    cands.append("C:/Users/Admin/l6queue/repo")
    for c in cands:
        if c and (Path(c) / "stack" / "scripts" / "r10rl_probe.py").exists():
            return Path(c)
    raise AssertionError("no checkout with stack/scripts/r10rl_probe.py found: set R10RLQ_REPO (a skip here would hide the argv checks)")


REPO = _find_repo()


def msys(p):
    s = str(p).replace("\\", "/")
    return "/" + s[0].lower() + s[2:] if len(s) > 1 and s[1] == ":" else s


def wr(p, text="x\n", mode=None):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    data = text.encode("utf-8") if isinstance(text, str) else text
    p.write_bytes(data)
    return p


# ------------------------------------------------------------------------------------------------------------ the stubs
PYSTUB = r"""#!/bin/bash
S=${STUB_STATE:?}; mkdir -p "$S"
if [ "${1:-}" = -c ]; then
  case "$2" in
    *gpu_lock.acquire*) if [ "${STUB_NO_TOKEN:-0}" = 1 ]; then echo NONE; else echo acq >> "$S/events"; echo TOK123 > "$S/token_held"; echo TOK123; fi; exit 0;;
    *gpu_lock.release*) echo rel >> "$S/events"; rm -f "$S/token_held"; exit 0;;
  esac
  exit 0
fi
script=${1##*/}; shift
ARGV=("$@")
get() { local i; for ((i=0;i<${#ARGV[@]};i++)); do [ "${ARGV[$i]}" = "$1" ] && { echo "${ARGV[$((i+1))]}"; return; }; done; }
{ echo "CALL $script"; echo "ENV TANITAD_R10_EVAL_RANK=${TANITAD_R10_EVAL_RANK:-}"; echo "ENV R7_GPU_LOCK=${R7_GPU_LOCK:-}"; echo "ENV PYTHONPATH=${PYTHONPATH:-}"
  for v in TANITAD_REPO R8_LAUNCH_TREE R8_EVAL_KIT R8_BATTERY_CODE R10RL_LABEL_PY R10RL_LABEL_PP REFCV6_REMAP_OVERRIDES REFCV7_KIT R8_MUTATION; do echo "ENV $v=${!v:-}"; done
  printf 'ARG %s\n' "$@"; echo "END"; } >> "$STUB_LOG"
case "$script" in
  r10rl_inputs.py)
    case "${ARGV[0]}" in
      bank-check)
        [ "${STUB_BANK_NOMARKER:-0}" = 1 ] && exit 0
        echo "ZZR10RL_BANKCHECK n=${STUB_BANK_N:-200} s_per_token=${STUB_BANK_RATE:-0.2} rigs=${STUB_BANK_RIGS:-yes}";;
      check-pick)
        d=$(get --dump); case "$d" in */sample_s1) v=${STUB_C1_S1:-PASS};; *) v=${STUB_C1_S0:-PASS};; esac
        echo "ZZR10RL_PICK_CONTROL {\"verdict\": \"$v\", \"mean_diff\": 0.1}"; [ "$v" = PASS ] && exit 0; exit 1;;
      check-human)
        v=${STUB_C3:-PASS}; echo "ZZR10RL_HUMAN_CONTROL {\"share_nc1\": 0.99, \"verdict\": \"$v\", \"n\": 3}"; [ "$v" = PASS ] && exit 0; exit 1;;
    esac;;
  r10rl_probe_read.py)
    out=$(get --out); [ "${STUB_READ_NOROW:-0}" = 1 ] && exit 0
    mkdir -p "$(dirname "$out")"; echo '{"x": 1}' > "$out"
    echo 'ZZR10RL_STAGE0 {"p0": "PASS", "r1": "PASS", "l1": "MISS", "row": "stub-row"}';;
  r10rl_probe.py)
    arm=$(get --arm); mode=$(get --mode); out=$(get --out); tf=$(get --tokens-file); go=$(get --go-file); tok=$(get --gpu-lock-token)
    [ -s "$go" ] || { echo "ZZREFUSE_no_go: --go-file missing or empty"; exit 10; }
    { [ -e "$S/token_held" ] && [ "$tok" = TOK123 ]; } || { echo "[r10rl] --device cuda without holding the GPU lock (gpu_lock.held_by)"; exit 1; }
    [ -e "${STUB_LOCKFILE:?}.held" ] || { echo "stub: the flock is not held"; exit 1; }
    case "${STUB_PROBE_FAIL:-}" in parity) echo "[r10rl] ZZR10RL_PARITY_FAIL tokX: bad"; exit 1;; nodone) echo "nothing"; exit 0;; esac
    mkdir -p "$out"
    if [ "$mode" = sample ]; then n=${STUB_SAMPLE_N:-2089}; pace=${STUB_PACE:-0.5}; b=0
    else b=${tf##*POOL_TOKENS_}; b=${b%.json}; n=$((b - 7)); pace=${STUB_PACE_POOL:-0.2}; fi
    echo "{\"n_tokens\": $n}" > "$out/meta_$arm.json"
    echo $$ > "$S/probe.pid"
    prev=$(cat "$out/.stub_done" 2>/dev/null); prev=${prev:-0}
    echo "NOTE $arm $b resume_from=$prev" >> "$STUB_LOG"
    if [ "${STUB_DIE_AT:-}" = "$b" ] && [ ! -e "$S/died" ]; then
      touch "$S/died"; echo 7000 > "$out/.stub_done"; touch "$out/part_${arm}_0001.npz"; echo "ZZR10RL_PROGRESS 25/$n 0.1 s/token"; exit 137
    fi
    for i in $(seq 1 ${STUB_PLINES:-4}); do echo "ZZR10RL_PROGRESS $((i * 25))/$n $pace s/token"; done
    [ "${STUB_SELF_TERM:-0}" = 1 ] && kill -TERM $PPID
    k=0; lim=$(( ${STUB_RUN_S:-0} * 10 )); if [ "$mode" = pool ]; then [ "${STUB_HANG_POOL:-0}" = 1 ] && lim=400; else [ "${STUB_HANG:-0}" = 1 ] && lim=400; fi
    while [ $k -lt $lim ]; do date +%s%N > "$S/alive"; sleep 0.1; k=$((k + 1)); done
    touch "$out/part_${arm}_0001.npz"; echo "$n" > "$out/.stub_done"
    echo "ZZR10RL_DONE arm=$arm mode=$mode n=${STUB_DONE_N:-$n} wall_s=1";;
esac
exit 0
"""
FLOCKSTUB = r"""#!/bin/bash
nonb=0; waits=""; ec=1
while [ $# -gt 0 ]; do case "$1" in -o) shift;; -n) nonb=1; shift;; -w) waits=$2; shift 2;; -E) ec=$2; shift 2;; *) break;; esac; done
f=$1; shift; held="$f.held"
echo "flock $nonb $f" >> "${STUB_STATE:?}/flock_calls"
if [ -e "$held" ]; then
  [ $nonb = 1 ] && exit 1
  k=0; while [ -e "$held" ] && [ $k -lt $(( ${waits:-0} * 5 )) ]; do sleep 0.2; k=$((k + 1)); done
  [ -e "$held" ] && exit "$ec"
fi
if [ $nonb = 1 ]; then "$@"; exit $?; fi
touch "$held"; "$@"; rc=$?; rm -f "$held"; exit $rc
"""
NVSTUB = r"""#!/bin/bash
n=${STUB_GPU_APPS:-0}; i=0; while [ $i -lt $n ]; do echo $((1000 + i)); i=$((i + 1)); done
exit 0
"""
DFSTUB = r"""#!/bin/bash
echo "Filesystem 1024-blocks Used Available Capacity Mounted"
echo "fake 999999999 1 ${STUB_FREE_KB:-52428800} 1% /"
"""


class World:
    def __init__(self, base: Path):
        self.base = base
        self.R = base / "r8ns"
        R = self.R
        self.NTD = R / "nt"
        self.IN = self.NTD / "r10rl_in"
        self.TREE = self.NTD / "r10rl_tree"
        self.OUT = self.NTD / "r10rl_out"
        self.STATUS = R / "podxfer" / "thor_r10rl.status"
        self.GO = self.NTD / "GO_R10RL_STAGE0.txt"
        self.LOCK = base / "gpulock" / "thor_gpu.lock"
        self.PROC = base / "proc"
        self.S = base / "stubstate"
        self.LOGF = base / "stubcalls.log"
        self.CK = self.NTD / "runs" / "nt-a1x-cont-s0" / "ckpt_ema_21837.pt"
        self.CFG = R / "ckpt" / "config.json"
        self.KITD = base / "evalkit"
        self.HOLD = self.NTD / "R10RL_HOLD.txt"
        self._build()

    def _build(self):
        R, NTD, IN, TREE = self.R, self.NTD, self.IN, self.TREE
        for rel in ("pool/POOL_TOKENS_5000.json", "pool/POOL_TOKENS_10000.json", "pool/POOL_TOKENS_20000.json", "pool/pool_inputs_20000.json.gz",
                    "hold/RL_HOLD_LOGS.txt", "human/sample_human_knots.json", "banked/r8sel_ema21837_R8_LEGAL.csv", "banked/r8sel_ema21837_R8_LEGAL_s1.csv"):
            wr(IN / rel, f"data of {rel}\n")
        self.write_sums()
        wr(TREE / "COMMIT.txt", COMMIT + "\n")
        for s in ("r10rl_probe.py", "r10rl_probe_read.py", "r10rl_inputs.py"):
            wr(TREE / "stack" / "scripts" / s, "# stub\n")
        wr(TREE / "taniteval" / "taniteval" / "bench" / "navsim" / "bridge.py", "# stub\n")
        wr(self.CK, "checkpoint bytes\n")
        wr(self.CFG, "{}\n")
        wr(NTD / "r10_code" / "navsim_pdm_targets.py")
        wr(NTD / "MANIFEST_A1.jsonl")
        wr(NTD / "RIGS_A1.json")
        (NTD / "v2ep_a1").mkdir(parents=True, exist_ok=True)
        (NTD / "runs.d").mkdir(parents=True, exist_ok=True)
        wr(R / "code" / "pkg" / "code" / "refcv8_bridge.py")
        wr(R / "code" / "pkg" / "code" / "run_bridge8.py")
        wr(R / "code" / "pkg" / "code" / "boot8.py")
        for f in ("r8_repoint.py", "refcv8_eval_remap_devbox.json"):
            wr(R / "code" / "batt" / f)
        (R / "overlay_scipy").mkdir(parents=True, exist_ok=True)
        for f in ("anchors/refc_anchors_6s_v0cond_alat_117.pt", "refcv7/map_hires_class_weights_train_100x30.json"):
            wr(self.KITD / "data" / f)
        c = self.INC = TREE / "FlyWheels" / "TanitAD_EvalFlyWheel" / "incoming"
        wr(c / "2026-09-28-refcv7-standard-tests" / "navsim" / "code" / "run_bridge7.py")
        wr(c / "2026-09-28-refcv7-standard-tests" / "navsim" / "code" / "gpu_lock.py")
        wr(c / "2026-09-23-refcv6-standard-tests" / "navsim" / "raw" / "inputs" / "road_plane_navhard_warmup_logs.json")
        self.write_tree_sums()
        N = R / "navtrain"
        wr(N / "NAVTRAIN_SAMPLE_TOKENS.json", '{"tokens": []}\n')
        wr(N / "inputs" / "navtrain_sample_inputs.json.gz")
        for d in ("frame_bank", "navsim_logs/trainval", "nsexp/r8sel_navtrain/metric_cache_navtrain_sample"):
            (N / d).mkdir(parents=True, exist_ok=True)
        (R / "navtrain_full" / "metric_cache_navtrain").mkdir(parents=True, exist_ok=True)
        (R / "podxfer").mkdir(parents=True, exist_ok=True)
        self.PROC.mkdir(parents=True, exist_ok=True)
        self.S.mkdir(parents=True, exist_ok=True)
        self.LOCK.parent.mkdir(parents=True, exist_ok=True)
        wr(self.GO, "go: the PI said yes (test)\n")
        b = self.base / "bin"
        for name, body in (("fakepy", PYSTUB), ("flock", FLOCKSTUB), ("nvidia-smi", NVSTUB), ("df", DFSTUB)):
            wr(b / name, body)
            os.chmod(b / name, 0o755)
        self.env = {
            "R10RLQ_EVAL_KIT": msys(self.KITD), "R10RLQ_R": msys(R), "R10RLQ_PY": msys(b / "fakepy"), "R10RLQ_NV_PY": msys(b / "fakepy"), "R10RLQ_FLOCK": msys(b / "flock"),
            "R10RLQ_NVSMI": msys(b / "nvidia-smi"), "R10RLQ_DF": msys(b / "df"), "R10RLQ_PROC_ROOT": msys(self.PROC),
            "R10RLQ_GPU_LOCK": msys(self.LOCK), "R10RLQ_CK_SHA_PIN": hashlib.sha256(self.CK.read_bytes()).hexdigest(),
            "R10RLQ_CFG_SHA_PIN": hashlib.sha256(self.CFG.read_bytes()).hexdigest(),
            "R10RLQ_POLL_S": "1", "R10RLQ_SETTLE_S": "0", "R10RLQ_PACE_POLL_S": "0.2", "R10RLQ_GPU_TRIES": "3", "R10RLQ_GPU_TRY_S": "0.1", "R10RLQ_WAIT_MAX_S": "600", "R10RLQ_LOCK_WAIT_S": "2",
            "R10RLQ_ENV": msys(ENVFILE), "STUB_STATE": msys(self.S), "STUB_LOG": msys(self.LOGF), "STUB_LOCKFILE": msys(self.LOCK),
            "CUDA_VISIBLE_DEVICES": "-1",
        }

    def write_sums(self):
        lines = []
        for p in sorted(self.IN.rglob("*")):
            if p.is_file() and p.name != "SHA256SUMS":
                lines.append(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  ./{p.relative_to(self.IN).as_posix()}\n")
        wr(self.IN / "SHA256SUMS", "".join(lines))

    def write_tree_sums(self):
        lines = [f"{hashlib.sha256(p.read_bytes()).hexdigest()}  ./{p.relative_to(self.TREE).as_posix()}\n" for p in sorted(self.TREE.rglob("*"))
                 if p.is_file() and p.name != "TREE_SHA256SUMS"]
        wr(self.TREE / "TREE_SHA256SUMS", "".join(lines))

    def add_proc(self, pid, *argv):
        d = self.PROC / str(pid)
        d.mkdir(parents=True, exist_ok=True)
        (d / "cmdline").write_bytes(b"\0".join(a.encode() for a in argv) + b"\0")

    def del_proc(self, pid):
        shutil.rmtree(self.PROC / str(pid), ignore_errors=True)

    # ---- reading what happened
    def markers(self):
        if not self.STATUS.exists():
            return []
        return [ln.split()[1] for ln in self.STATUS.read_text(encoding="utf-8").splitlines() if len(ln.split()) > 1]

    def status_text(self):
        return self.STATUS.read_text(encoding="utf-8") if self.STATUS.exists() else ""

    def calls(self):
        out, cur = [], None
        if not self.LOGF.exists():
            return out
        for ln in self.LOGF.read_text(encoding="utf-8").splitlines():
            if ln.startswith("CALL "):
                cur = {"script": ln[5:], "args": [], "env": {}}
            elif ln.startswith("ENV ") and cur is not None:
                k, _, v = ln[4:].partition("=")
                cur["env"][k] = v
            elif ln.startswith("ARG ") and cur is not None:
                cur["args"].append(ln[4:])
            elif ln == "END" and cur is not None:
                out.append(cur)
                cur = None
        return out

    def notes(self):
        return [ln for ln in self.LOGF.read_text(encoding="utf-8").splitlines() if ln.startswith("NOTE ")] if self.LOGF.exists() else []

    def events(self):
        p = self.S / "events"
        return p.read_text(encoding="utf-8").split() if p.exists() else []

    def check_invariants(self):
        """The lock and the token are free after EVERY run, whatever path it took."""
        assert not Path(str(self.LOCK) + ".held").exists(), "the GPU flock is still held"
        assert not (self.S / "token_held").exists(), "the gpu_lock token was not released"
        ev = self.events()
        assert ev.count("acq") == ev.count("rel"), f"token acquired {ev.count('acq')}x, released {ev.count('rel')}x"


class Run:
    def __init__(self, rc, out, w):
        self.rc, self.out, self.w = rc, out, w
        self.markers = w.markers()
        self.calls = w.calls()

    def has(self, marker):
        return marker in self.markers

    def scripts(self):
        return [c["script"] + ":" + (c["args"][0] if c["script"] == "r10rl_inputs.py" else "") for c in self.calls]


def run_queue(w, args=(), env=None, timeout=240, invariants=True, base_env=True):
    e = dict(os.environ)
    e.update(w.env)
    e.update(env or {})
    e.pop("R10RLQ_UNDER_LOCK", None) if "R10RLQ_UNDER_LOCK" not in (env or {}) else None
    p = subprocess.run([BASH, msys(SCRIPT), *args], env=e, capture_output=True, text=True, encoding="utf-8", timeout=timeout, cwd=str(w.base), stdin=subprocess.DEVNULL)
    r = Run(p.returncode, p.stdout + p.stderr, w)
    if invariants:
        w.check_invariants()
    return r


def start_queue(w, args=(), env=None):
    e = dict(os.environ)
    e.update(w.env)
    e.update(env or {})
    return subprocess.Popen([BASH, msys(SCRIPT), *args], env=e, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", cwd=str(w.base), stdin=subprocess.DEVNULL)


def wait_marker(w, marker, timeout=40):
    t = time.time()
    while time.time() - t < timeout:
        if marker in w.status_text():
            return True
        time.sleep(0.2)
    return False


@pytest.fixture
def w(tmp_path):
    return World(tmp_path)


# ------------------------------------------------------------------------------------------------------------ real parsers
@pytest.fixture(scope="session")
def real():
    sys.path.insert(0, str(REPO / "stack" / "scripts"))
    sys.path.insert(0, str(REPO / "stack"))
    import r10rl_inputs as RI
    import r10rl_probe as RP
    import r10rl_probe_read as RR
    return RP, RI, RR


class _Captured(Exception):
    def __init__(self, ns):
        self.ns = ns


def parse_reader(RR, argv, monkeypatch):
    orig = argparse.ArgumentParser.parse_args

    def pa(self, args=None, namespace=None):
        raise _Captured(orig(self, args, namespace))
    monkeypatch.setattr(argparse.ArgumentParser, "parse_args", pa)
    try:
        RR.main(argv)
    except _Captured as c:
        return c.ns
    raise AssertionError("reader did not reach parse_args")


def parse_call(real, call, monkeypatch):
    RP, RI, RR = real
    if call["script"] == "r10rl_probe.py":
        return RP.parse(call["args"])
    if call["script"] == "r10rl_inputs.py":
        return RI.parse(call["args"])
    return parse_reader(RR, call["args"], monkeypatch)


def base(p):
    return Path(p).name


# ------------------------------------------------------------------------------------------------------------ happy path
def test_happy_path_argv_matches_real_parsers(w, real, monkeypatch):
    r = run_queue(w, env={"REFCV6_REMAP_OVERRIDES": "/leak", "REFCV7_KIT": "/leak", "R8_MUTATION": "wrong_token"})      # inherited values must not reach the probe
    assert r.rc == 0, r.out
    assert r.scripts() == ["r10rl_inputs.py:bank-check", "r10rl_probe.py:", "r10rl_inputs.py:check-pick", "r10rl_inputs.py:check-human", "r10rl_probe.py:",
                           "r10rl_inputs.py:check-pick", "r10rl_probe.py:", "r10rl_probe.py:", "r10rl_probe.py:", "r10rl_probe_read.py:"]
    ns = [parse_call(real, c, monkeypatch) for c in r.calls]
    bank, a0, c1a, c3, a1, c1b, b5, b10, b20, rd = ns
    # bank-check: 200 clips on the pool list, rigs given
    assert (bank.cmd, bank.n, base(bank.tokens_file), base(bank.rigs), base(bank.manifest)) == ("bank-check", 200, "POOL_TOKENS_20000.json", "RIGS_A1.json", "MANIFEST_A1.jsonl")
    # run A: sample, both seeds, chains on, three doses, the sample's own bank, human plan
    for ns_, arm, outd in ((a0, "R8_LEGAL", "sample_s0"), (a1, "R8_LEGAL_s1", "sample_s1")):
        assert (ns_.arm, ns_.mode, ns_.chains, ns_.doses, ns_.bank1_kind, ns_.device) == (arm, "sample", "on", "D1,D2,D3", "navtest", "cuda")
        assert base(ns_.out) == outd and base(ns_.tokens_file) == "NAVTRAIN_SAMPLE_TOKENS.json" and base(ns_.human_knots) == "sample_human_knots.json"
        assert base(ns_.go_file) == "GO_R10RL_STAGE0.txt" and ns_.gpu_lock_token == "TOK123" and base(ns_.ckpt) == "ckpt_ema_21837.pt"
        assert base(ns_.metric_cache) == "metric_cache_navtrain_sample" and base(ns_.road_plane).startswith("road_plane") and ns_.label_workers == 10
        assert ns_.hold_file == "" and ns_.label_backend == "pdm" and not ns_.dry and not ns_.limit and base(ns_.pdm_code_dir) == "r10_code"
        assert base(ns_.label_python) == "thor_label_py.sh"
    # controls: C1 seed 0 as named, seed 1 with the two csv files swapped, C3 on seed 0
    assert (base(c1a.dump), base(c1a.banked), base(c1a.banked_other_seed)) == ("sample_s0", "r8sel_ema21837_R8_LEGAL.csv", "r8sel_ema21837_R8_LEGAL_s1.csv")
    assert (base(c1b.dump), base(c1b.banked), base(c1b.banked_other_seed)) == ("sample_s1", "r8sel_ema21837_R8_LEGAL_s1.csv", "r8sel_ema21837_R8_LEGAL.csv")
    assert (c3.cmd, base(c3.dump)) == ("check-human", "sample_s0")
    # run B: pool 5,000 -> 10,000 -> 20,000, ONE --out, v2ep, hold file, chains off
    outs = {ns_.out for ns_ in (b5, b10, b20)}
    assert len(outs) == 1 and base(next(iter(outs))) == "pool"
    for ns_, n in ((b5, 5000), (b10, 10000), (b20, 20000)):
        assert (ns_.arm, ns_.mode, ns_.chains, ns_.bank1_kind, ns_.device) == ("R8_LEGAL", "pool", "off", "v2ep", "cuda")
        assert base(ns_.tokens_file) == f"POOL_TOKENS_{n}.json" and base(ns_.hold_file) == "RL_HOLD_LOGS.txt" and base(ns_.v2ep_manifest) == "MANIFEST_A1.jsonl"
        assert base(ns_.v2ep_rigs) == "RIGS_A1.json" and base(ns_.inputs) == "pool_inputs_20000.json.gz" and ns_.gpu_lock_token == "TOK123"
        assert base(ns_.metric_cache) == "metric_cache_navtrain" and base(ns_.bank1) == "v2ep_a1" and ns_.human_knots == "" and base(ns_.go_file) == "GO_R10RL_STAGE0.txt"
    # reader
    assert rd.expect_hold == 108 and base(rd.hold_file) == "RL_HOLD_LOGS.txt" and base(rd.out) == "read.json" and rd.pool == [rd.pool[0]] and base(rd.pool[0]) == "pool"
    assert (base(rd.sample_s0), base(rd.sample_s1), base(rd.taniteval_dir)) == ("sample_s0", "sample_s1", "taniteval") and rd.expect_sample == 2089
    # env of the probe calls
    for c in r.calls:
        assert c["env"]["TANITAD_R10_EVAL_RANK"] == "blended"
        assert c["env"]["R7_GPU_LOCK"].endswith("state/r10rl_gpu_token.lock")
        e, tree = c["env"], msys(w.TREE)
        pp = e["PYTHONPATH"].split(":")
        assert pp[:2] == [tree + "/stack", tree + "/taniteval"] and pp[-1].endswith("/overlay_scipy") and not any("navsim-v11" in x for x in pp)      # the probe
        assert e["TANITAD_REPO"] == e["R8_LAUNCH_TREE"] == tree and e["R8_BATTERY_CODE"].endswith("/code/batt") and e["R8_EVAL_KIT"] == msys(w.KITD)        # boot8.py refuses without
        lp = e["R10RL_LABEL_PP"].split(":")
        assert "navsim-v11" in lp[0] and not any("overlay_scipy" in x for x in lp) and e["R10RL_LABEL_PY"].endswith("/fakepy")                          # the label workers
        assert e["REFCV6_REMAP_OVERRIDES"] == e["REFCV7_KIT"] == e["R8_MUTATION"] == ""
    # markers, in order, and the final row
    want = ["ZZR10RLQ_START", "ZZR10RLQ_WAITED", "ZZR10RLQ_LOCK_WAIT", "ZZR10RLQ_LOCK_HELD", "ZZR10RLQ_TOKEN_TAKEN", "ZZR10RLQ_BANKCHECK_OK", "ZZR10RLQ_A_s0_DONE",
            "ZZR10RLQ_C1_S0_PASS", "ZZR10RLQ_C3_PASS", "ZZR10RLQ_A_s1_DONE", "ZZR10RLQ_C1_S1_PASS", "ZZR10RLQ_B_5000_DONE", "ZZR10RLQ_B_10000_DONE",
            "ZZR10RLQ_B_20000_DONE", "ZZR10RLQ_READ_DONE", "ZZR10RLQ_SUMS_DONE", "ZZR10RLQ_DONE", "ZZR10RLQ_TOKEN_RELEASED", "ZZR10RLQ_END"]
    pos = [r.markers.index(m) for m in want]
    assert pos == sorted(pos), (want, r.markers)
    done = [ln for ln in w.status_text().splitlines() if " ZZR10RLQ_DONE " in ln][0]
    assert 'c3=PASS' in done and '"row": "stub-row"' in done and '"l1": "MISS"' in done
    # the sums file lists every output and verifies
    sums = (w.OUT / "SHA256SUMS_STAGE0.txt").read_text(encoding="utf-8")
    for need in ("sample_s0/part_R8_LEGAL_0001.npz", "sample_s1/part_R8_LEGAL_s1_0001.npz", "pool/part_R8_LEGAL_0001.npz", "read.json", "log/read.log"):
        assert need in sums, need
    assert "state/" not in sums
    chk = subprocess.run([BASH, "-c", f"cd {msys(w.OUT)} && sha256sum -c --quiet SHA256SUMS_STAGE0.txt"], capture_output=True, text=True, encoding="utf-8")
    assert chk.returncode == 0, chk.stdout + chk.stderr
    # the script never wrote a go file and never deleted: the go file is exactly what the test wrote
    assert w.GO.read_text(encoding="utf-8").startswith("go: the PI")


def test_rerun_after_done_launches_nothing_new(w):
    r1 = run_queue(w)
    assert r1.has("ZZR10RLQ_DONE")
    n = len(w.calls())
    r2 = run_queue(w)
    assert r2.rc == 0 and len(w.calls()) == n and r2.has("ZZR10RLQ_DONE")


# ------------------------------------------------------------------------------------------------------------ refusals (step 1)
def _no_side_effects(w, r):
    assert w.calls() == [], "nothing may be launched after a refusal"
    assert not (w.S / "flock_calls").exists(), "the lock must not be touched by a refusal"
    assert w.events() == []
    assert not w.OUT.joinpath("sample_s0").exists()


def test_refuse_no_go_file(w):
    w.GO.unlink()
    r = run_queue(w)
    assert r.rc == 10 and r.has("ZZR10RLQ_REFUSE_no_go"), r.out
    _no_side_effects(w, r)


def test_refuse_empty_go_file(w):
    w.GO.write_bytes(b"")
    r = run_queue(w)
    assert r.rc == 10 and r.has("ZZR10RLQ_REFUSE_no_go")
    _no_side_effects(w, r)


def test_refuse_inputs_sha_mismatch(w):
    (w.IN / "banked" / "r8sel_ema21837_R8_LEGAL.csv").write_text("changed\n", encoding="utf-8")
    r = run_queue(w)
    assert r.rc == 11 and r.has("ZZR10RLQ_REFUSE_inputs_sha"), r.out
    _no_side_effects(w, r)


def test_refuse_inputs_sums_missing(w):
    (w.IN / "SHA256SUMS").unlink()
    r = run_queue(w)
    assert r.rc == 11 and r.has("ZZR10RLQ_REFUSE_inputs_sha")
    _no_side_effects(w, r)


def test_refuse_commit_mismatch(w):
    wr(w.TREE / "COMMIT.txt", "0" * 40 + "\n")
    r = run_queue(w)
    assert r.rc == 11 and r.has("ZZR10RLQ_REFUSE_commit")
    _no_side_effects(w, r)


def test_refuse_commit_file_missing(w):
    (w.TREE / "COMMIT.txt").unlink()
    r = run_queue(w)
    assert r.rc == 11 and r.has("ZZR10RLQ_REFUSE_commit")


def test_refuse_checkpoint_sha(w):
    w.CK.write_text("another checkpoint\n", encoding="utf-8")
    r = run_queue(w)
    assert r.rc == 11 and r.has("ZZR10RLQ_REFUSE_ckpt_sha")
    _no_side_effects(w, r)


def test_refuse_config_sha(w):
    w.CFG.write_text('{"a": 1}\n', encoding="utf-8")
    r = run_queue(w)
    assert r.rc == 11 and r.has("ZZR10RLQ_REFUSE_config_sha")
    _no_side_effects(w, r)


def test_refuse_low_disk(w):
    r = run_queue(w, env={"STUB_FREE_KB": str(4 * 1048576)})
    assert r.rc == 12 and r.has("ZZR10RLQ_REFUSE_disk"), r.out
    _no_side_effects(w, r)


def test_disk_exactly_at_floor_is_enough(w):
    r = run_queue(w, env={"STUB_FREE_KB": str(5 * 1048576)})
    assert r.rc == 0 and r.has("ZZR10RLQ_DONE")


@pytest.mark.parametrize("rel", ["r10rl_in/banked/r8sel_ema21837_R8_LEGAL_s1.csv", "MANIFEST_A1.jsonl", "RIGS_A1.json", "r10_code/navsim_pdm_targets.py",
                                 "../code/pkg/code/boot8.py", "../code/batt/r8_repoint.py", "../code/batt/refcv8_eval_remap_devbox.json",
                                 "../../evalkit/data/anchors/refc_anchors_6s_v0cond_alat_117.pt",
                                 "r10rl_in/human/sample_human_knots.json"])
def test_refuse_missing_input(w, rel):
    p = w.NTD / rel
    if rel.startswith("r10rl_in"):
        p.unlink()
        w.write_sums()
    else:
        p.unlink()
    r = run_queue(w)
    assert r.rc == 10 and r.has("ZZR10RLQ_REFUSE_missing_input"), r.out
    _no_side_effects(w, r)


def test_refuse_missing_gpu_lock_py(w):
    (w.INC / "2026-09-28-refcv7-standard-tests" / "navsim" / "code" / "gpu_lock.py").unlink()
    w.write_tree_sums()
    r = run_queue(w)
    assert r.rc == 10 and r.has("ZZR10RLQ_REFUSE_missing_input")


def test_refuse_when_the_hold_file_exists(w):
    wr(w.HOLD, "R10-BEV is LEVER-PASS: other base checkpoint\n")
    r = run_queue(w)
    assert r.rc == 10 and r.has("ZZR10RLQ_REFUSE_hold") and "LEVER-PASS" in w.status_text()
    _no_side_effects(w, r)


def test_a_hold_file_written_while_the_queue_waits_stops_it(w):
    w.add_proc(9001, "bash", "/x/thor_run_queue2.sh")
    p = start_queue(w)
    try:
        assert wait_marker(w, "ZZR10RLQ_WAIT ")
        wr(w.HOLD, "other base\n")
        w.del_proc(9001)
        assert p.wait(timeout=60) == 10
    finally:
        p.kill()
    assert "ZZR10RLQ_REFUSE_hold" in w.status_text() and w.calls() == []
    w.check_invariants()


def test_refuse_changed_or_unlisted_tree(w):
    wr(w.TREE / "stack" / "scripts" / "r10rl_probe.py", "# another probe\n")
    r = run_queue(w)
    assert r.rc == 11 and r.has("ZZR10RLQ_REFUSE_tree_sha"), r.out
    _no_side_effects(w, r)


def test_refuse_tree_without_sums(w):
    (w.TREE / "TREE_SHA256SUMS").unlink()
    r = run_queue(w)
    assert r.rc == 11 and r.has("ZZR10RLQ_REFUSE_tree_sha")
    _no_side_effects(w, r)


def test_label_wrapper_gives_the_workers_their_own_path_and_passes_the_arguments(tmp_path):
    fake = wr(tmp_path / "py39", '#!/bin/bash\necho "PP=$PYTHONPATH"; printf "A=%s\\n" "$@"; cat\n')
    os.chmod(fake, 0o755)
    e = dict(os.environ, PYTHONPATH="/probe/overlay_scipy", R10RL_LABEL_PY=msys(fake), R10RL_LABEL_PP="/nv/navsim-v11:/t/taniteval")
    wrap = msys(SCRIPT.parent / "thor_label_py.sh")
    p = subprocess.run([BASH, wrap, "-u", "/t/w orker.py", "/r10_code"], env=e, input="frames", capture_output=True, text=True, encoding="utf-8")
    assert p.returncode == 0 and p.stdout.splitlines() == ["PP=/nv/navsim-v11:/t/taniteval", "A=-u", "A=/t/w orker.py", "A=/r10_code", "frames"]
    e.pop("R10RL_LABEL_PP")
    assert subprocess.run([BASH, wrap, "-u"], env=e, capture_output=True, stdin=subprocess.DEVNULL).returncode != 0


def test_the_scan_does_not_find_itself_in_a_real_process_list(tmp_path):
    """First launch on Thor, 2026-12-13: `dup=$(scan_all ...)` runs in a subshell with the script's own argv, so the script refused itself.
    The fake /proc of the other tests has no such entry; here the real one is scanned, under a name no other test uses."""
    txt = SCRIPT.read_text(encoding="utf-8")
    body = txt[txt.index("scan_all() {"):txt.index("s3_state() {")]
    name = f"scanself_{os.getpid()}_{time.time_ns()}.sh"
    h = wr(tmp_path / name, "#!/bin/bash\nPROC_ROOT=/proc\n" + body + f'if [ "${{1:-}}" = hold ]; then read -r _; exit 0; fi\nx=$(scan_all "{name}"); echo "found=[$x]"\n')
    alone = subprocess.run([BASH, msys(h)], capture_output=True, text=True, encoding="utf-8", stdin=subprocess.DEVNULL)
    assert alone.stdout.strip() == "found=[]", alone.stdout + alone.stderr
    other = subprocess.Popen([BASH, msys(h), "hold"], stdin=subprocess.PIPE)          # the control: a real second copy IS found
    try:
        time.sleep(1.5)
        two = subprocess.run([BASH, msys(h)], capture_output=True, text=True, encoding="utf-8", stdin=subprocess.DEVNULL)
        assert f":{name}]" in two.stdout, two.stdout + two.stderr
    finally:
        other.stdin.close()
        other.wait(timeout=20)


def test_refuse_second_instance(w):
    w.add_proc(9003, "bash", "/x/thor_r10rl_stage0.sh")
    r = run_queue(w)
    assert r.rc == 14 and "ZZR10RLQ_REFUSE_already_running" in r.out
    _no_side_effects(w, r)


def test_refuse_bad_argument(w):
    r = run_queue(w, args=("--go",))
    assert r.rc == 9 and "ZZR10RLQ_REFUSE_usage" in r.out
    _no_side_effects(w, r)


# ------------------------------------------------------------------------------------------------------------ the wait (step 2)
@pytest.mark.parametrize("name", ARMED)
def test_waits_for_each_armed_process_then_goes(w, name):
    w.add_proc(9100, "/bin/bash", f"/home/nvidia/some/dir/{name}", "RUN")
    p = start_queue(w)
    try:
        assert wait_marker(w, "ZZR10RLQ_WAIT "), "no WAIT marker while an armed process is alive"
        time.sleep(1.5)
        assert w.calls() == [] and not (w.S / "flock_calls").exists() and p.poll() is None, "it must neither launch nor take the lock while waiting"
        w.del_proc(9100)
        out, _ = p.communicate(timeout=120)
    finally:
        if p.poll() is None:
            p.kill()
    assert p.returncode == 0, out
    m = w.markers()
    assert "ZZR10RLQ_WAITED" in m and "ZZR10RLQ_DONE" in m
    w.check_invariants()


def test_wait_names_the_pids(w):
    w.add_proc(9100, "bash", "/x/sup_refcv7.sh", "nt-r10bev-s0", "/x/runs.d")
    w.add_proc(9101, "python", "/x/refc_v3_train.py", "--arm", "hier")
    p = start_queue(w)
    try:
        assert wait_marker(w, "ZZR10RLQ_WAIT ")
        t = w.status_text()
        assert "9100:sup_refcv7.sh" in t and "9101:refc_v3_train.py" in t
    finally:
        p.kill()
        p.communicate()


@pytest.mark.parametrize("argv", [["/bin/bash", "-c", "pgrep -f thor_run_queue2.sh"], ["vim", "/x/thor_run_queue2.sh.bak"], ["tail", "-f", "/x/thor_q2.out"],
                                  ["bash", "/x/not_sup_refcv7.sh"], ["python", "/x/tools/refc_v3_train.py.old"]])
def test_substring_of_a_path_or_a_command_string_never_blocks(w, argv):
    w.add_proc(9200, *argv)
    r = run_queue(w, timeout=120)
    assert r.rc == 0 and not r.has("ZZR10RLQ_WAIT") and r.has("ZZR10RLQ_DONE"), r.out


def test_finished_queues_with_refusals_and_failures_do_not_block(w):
    wr(w.R / "podxfer" / "thor_reads.status", "2026-12-13T08:44:53Z ZZREADS-REFUSE_no_go_file AMENDMENT_ACK_THOR_R10BEV.txt\n")
    wr(w.R / "podxfer" / "thor_q2.out", "thor_run_queue2 start x\nZZREFUSE_trainer_running 123:refc_v3_train.py\nZZTHORQ2_STEP_END xtac rc=14\n")
    r = run_queue(w, timeout=120)
    assert r.rc == 0 and r.has("ZZR10RLQ_DONE")
    waited = [ln for ln in w.status_text().splitlines() if "ZZR10RLQ_WAITED" in ln][0]
    assert "ZZREADS-REFUSE_no_go_file" in waited and "ZZTHORQ2_STEP_END xtac rc=14" in waited and "bev=not_done" in waited


def test_wait_times_out_with_a_marker(w):
    w.add_proc(9100, "bash", "/x/thor_run_queue2.sh")
    r = run_queue(w, env={"R10RLQ_WAIT_MAX_S": "2"}, timeout=60)
    assert r.rc == 12 and r.has("ZZR10RLQ_REFUSE_wait_timeout")
    assert w.calls() == [] and not (w.S / "flock_calls").exists()


def test_idle_must_hold_after_the_settle_pause(w):
    """A process that appears during the settle pause sends the script back to waiting."""
    def later():
        time.sleep(1.2)
        w.add_proc(9300, "bash", "/x/thor_xtac.sh")
        time.sleep(3.0)
        w.del_proc(9300)
    t = threading.Thread(target=later)
    t.start()
    r = run_queue(w, env={"R10RLQ_SETTLE_S": "2"}, timeout=120)
    t.join()
    assert r.rc == 0 and r.has("ZZR10RLQ_WAIT") and r.has("ZZR10RLQ_DONE"), r.out


# ------------------------------------------------------------------------------------------------------------ S3 has priority
@pytest.mark.parametrize("argv", [["bash", "/x/stack/ops/sup_refcv7.sh", "nt-r10s3h-s0", "/x/runs.d"], ["bash", "/x/thor_run_queue3.sh", "arm:h0"],
                                  ["bash", "/x/r10s3_prelaunch.sh", "h0"]])
def test_s3_running_or_armed_exits_with_a_marker(w, argv):
    w.add_proc(9400, *argv)
    r = run_queue(w)
    assert r.rc == 0 and r.has("ZZR10RLQ_S3_PRIORITY"), r.out
    _no_side_effects(w, r)


def test_s3_manifest_in_runs_d_means_armed(w):
    wr(w.NTD / "runs.d" / "nt-r10s3f-s0.env", "export COMMIT=abc\n")
    r = run_queue(w)
    assert r.rc == 0 and r.has("ZZR10RLQ_S3_PRIORITY") and "env:nt-r10s3f-s0" in w.status_text()
    _no_side_effects(w, r)


def test_finished_s3_run_does_not_block(w):
    wr(w.NTD / "runs.d" / "nt-r10s3h-s0.env", "export COMMIT=abc\n")
    wr(w.NTD / "runs" / "nt-r10s3h-s0" / "summary.json", '{"done": true, "final_step": 24956}\n')
    r = run_queue(w, timeout=120)
    assert r.rc == 0 and r.has("ZZR10RLQ_DONE") and not r.has("ZZR10RLQ_S3_PRIORITY")


def test_r10bev_trainer_alone_is_not_s3(w):
    w.add_proc(9401, "bash", "/x/sup_refcv7.sh", "nt-r10bev-s0", "/x/runs.d")
    w.add_proc(9402, "bash", "/x/r10s3_e5_chain.sh", "RUN")
    p = start_queue(w)
    try:
        assert wait_marker(w, "ZZR10RLQ_WAIT ")
        assert "S3_PRIORITY" not in w.status_text()
    finally:
        p.kill()
        p.communicate()


def test_s3_appearing_while_waiting_stops_the_wait(w):
    w.add_proc(9500, "bash", "/x/sup_refcv7.sh", "nt-r10bev-s0", "/x/runs.d")
    p = start_queue(w)
    try:
        assert wait_marker(w, "ZZR10RLQ_WAIT ")
        w.add_proc(9501, "bash", "/x/thor_run_queue3.sh", "mech", "arm:h0")
        out, _ = p.communicate(timeout=60)
    finally:
        if p.poll() is None:
            p.kill()
    assert p.returncode == 0 and "ZZR10RLQ_S3_PRIORITY" in w.status_text() and w.calls() == []


# ------------------------------------------------------------------------------------------------------------ the lock (step 3)
def test_lock_not_held_when_run_inside_without_the_outer(w):
    r = run_queue(w, env={"R10RLQ_UNDER_LOCK": "1"})
    assert r.rc == 15 and r.has("ZZR10RLQ_REFUSE_gpu_lock_not_held")
    assert w.calls() == [] and w.events() == []


def test_busy_after_the_lock_never_waits(w):
    Path(str(w.LOCK) + ".held").write_text("x", encoding="utf-8")
    w.add_proc(9600, "bash", "/x/thor_xtac.sh")
    r = run_queue(w, env={"R10RLQ_UNDER_LOCK": "1"}, invariants=False)
    Path(str(w.LOCK) + ".held").unlink()
    assert r.rc == 14 and r.has("ZZR10RLQ_REFUSE_busy_after_lock") and w.calls() == [] and w.events() == []


def test_s3_found_after_the_lock_exits(w):
    Path(str(w.LOCK) + ".held").write_text("x", encoding="utf-8")
    w.add_proc(9601, "bash", "/x/thor_run_queue3.sh", "arm:h0")
    r = run_queue(w, env={"R10RLQ_UNDER_LOCK": "1"}, invariants=False)
    Path(str(w.LOCK) + ".held").unlink()
    assert r.rc == 0 and r.has("ZZR10RLQ_S3_PRIORITY") and w.calls() == []


def test_gpu_busy_refuses_and_frees_the_lock(w):
    r = run_queue(w, env={"STUB_GPU_APPS": "1"})
    assert r.rc == 14 and r.has("ZZR10RLQ_REFUSE_gpu_busy") and w.calls() == [] and w.events() == []


def test_one_failed_gpu_query_does_not_end_the_queue(w):
    """The dev-box suite of 2026-12-13 lost a run to a single empty answer. One bad answer, then good ones: the queue goes on."""
    (w.base / "bin" / "nvidia-smi").write_text('#!/bin/bash\n[ -e "$STUB_STATE/asked" ] && exit 0\ntouch "$STUB_STATE/asked"; exit 9\n', encoding="utf-8")
    r = run_queue(w)
    assert r.rc == 0 and r.has("ZZR10RLQ_DONE") and r.markers.count("ZZR10RLQ_GPU_RETRY") == 1, r.out


def test_gpu_retry_defaults():
    env = {k: v for k, v in os.environ.items() if not k.startswith("R10RLQ_")}
    assert subprocess.run([BASH, "-c", f'. {msys(ENVFILE)}; echo "$GPU_TRIES $GPU_TRY_S"'], env=env, capture_output=True, text=True, encoding="utf-8").stdout.split() == ["10", "30"]


def test_nvidia_smi_failure_is_not_a_free_gpu(w):
    (w.base / "bin" / "nvidia-smi").write_text("#!/bin/bash\nexit 9\n", encoding="utf-8")
    r = run_queue(w)
    assert r.rc == 14 and r.has("ZZR10RLQ_REFUSE_gpu_busy") and w.calls() == []


def test_lock_held_by_another_job_times_out_with_a_marker(w):
    Path(str(w.LOCK) + ".held").write_text("x", encoding="utf-8")
    r = run_queue(w, env={"R10RLQ_LOCK_WAIT_S": "1"}, invariants=False)
    Path(str(w.LOCK) + ".held").unlink()
    assert r.rc == 14 and r.has("ZZR10RLQ_REFUSE_lock_timeout") and w.calls() == []


def test_no_token_refuses_and_frees_the_lock(w):
    r = run_queue(w, env={"STUB_NO_TOKEN": "1"})
    assert r.rc == 14 and r.has("ZZR10RLQ_REFUSE_token") and w.calls() == []


# ------------------------------------------------------------------------------------------------------------ the stops
def test_bank_check_slow_stops_before_any_probe(w):
    r = run_queue(w, env={"STUB_BANK_RATE": "0.62"})
    assert r.rc == 20 and r.has("ZZR10RLQ_STOP_bankcheck_slow"), r.out
    assert r.scripts() == ["r10rl_inputs.py:bank-check"]


def test_bank_check_at_exactly_the_limit_goes_on(w):
    r = run_queue(w, env={"STUB_BANK_RATE": "0.5"})
    assert r.rc == 0 and r.has("ZZR10RLQ_BANKCHECK_OK")


@pytest.mark.parametrize("env", [{"STUB_BANK_NOMARKER": "1"}, {"STUB_BANK_RIGS": "no"}, {"STUB_BANK_N": "17"}])
def test_bank_check_without_a_good_marker_stops(w, env):
    r = run_queue(w, env=env)
    assert r.rc == 23 and any(m.startswith("ZZR10RLQ_STOP_bankcheck_") for m in r.markers), r.out
    assert r.scripts() == ["r10rl_inputs.py:bank-check"]


def test_pace_guard_stops_run_a_and_kills_only_the_probe(w):
    r = run_queue(w, env={"STUB_PACE": "1.9", "STUB_HANG": "1"}, timeout=120)
    assert r.rc == 21 and r.has("ZZR10RLQ_STOP_pace_A_s0"), r.out
    assert "s_per_token=1.9 after 100 new clips" in w.status_text()
    assert [c["script"] for c in r.calls] == ["r10rl_inputs.py", "r10rl_probe.py"], "no control, no further run after the pace stop"
    a = (w.S / "alive").read_text(encoding="utf-8")
    time.sleep(1.0)
    assert (w.S / "alive").read_text(encoding="utf-8") == a, "the probe it started must be dead"
    assert not (w.STATUS.parent / "x").exists()


def test_pace_guard_is_not_tripped_below_the_limit(w):
    r = run_queue(w, env={"STUB_PACE": "1.49"})
    assert r.rc == 0 and r.has("ZZR10RLQ_DONE")


def test_pace_guard_waits_for_100_clips(w):
    r = run_queue(w, env={"STUB_PACE": "9.0", "STUB_PLINES": "3", "STUB_RUN_S": "1", "STUB_PACE_POOL": "0.2"})
    assert r.rc == 0 and r.has("ZZR10RLQ_DONE") and not any("pace" in m for m in r.markers)


def test_pool_pace_guard_uses_its_own_limit(w):
    r = run_queue(w, env={"STUB_PACE_POOL": "0.45", "STUB_HANG_POOL": "1"}, timeout=120)
    assert r.rc == 21 and r.has("ZZR10RLQ_STOP_pace_B_5000"), r.out
    assert r.has("ZZR10RLQ_A_s1_DONE") and not r.has("ZZR10RLQ_B_5000_DONE")
    assert r.scripts()[-1] == "r10rl_probe.py:" and not any("10000" in " ".join(c["args"]) for c in r.calls)


def test_c1_seed0_not_pass_stops_everything(w):
    r = run_queue(w, env={"STUB_C1_S0": "FAIL"})
    assert r.rc == 40 and r.has("ZZR10RLQ_STOP_C1_s0"), r.out
    assert r.scripts() == ["r10rl_inputs.py:bank-check", "r10rl_probe.py:", "r10rl_inputs.py:check-pick"]
    assert "ZZR10RLQ_C3_PASS" not in r.markers


def test_c1_no_verdict_is_also_a_stop(w):
    r = run_queue(w, env={"STUB_C1_S0": "NO VERDICT"})
    assert r.rc == 40 and "verdict=NO VERDICT" in w.status_text()


def test_c1_with_no_marker_at_all_is_a_stop(w):
    (w.base / "bin" / "fakepy").write_text(PYSTUB.replace('echo "ZZR10RL_PICK_CONTROL', 'echo "nothing_PICK_CONTROL'), encoding="utf-8")
    r = run_queue(w)
    assert r.rc == 40 and "verdict=NONE" in w.status_text()


def test_c1_seed1_not_pass_stops_before_the_pool(w):
    r = run_queue(w, env={"STUB_C1_S1": "FAIL"})
    assert r.rc == 40 and r.has("ZZR10RLQ_STOP_C1_s1") and r.has("ZZR10RLQ_A_s1_DONE")
    assert not any(c["script"] == "r10rl_probe.py" and "--mode" in c["args"] and c["args"][c["args"].index("--mode") + 1] == "pool" for c in r.calls)


def test_c3_not_pass_goes_on_and_the_final_row_says_r1_has_no_verdict(w):
    r = run_queue(w, env={"STUB_C3": "FAIL"})
    assert r.rc == 0 and r.has("ZZR10RLQ_C3_NOT_PASS") and r.has("ZZR10RLQ_DONE")
    done = [ln for ln in w.status_text().splitlines() if " ZZR10RLQ_DONE " in ln][0]
    assert "NOT_PASS(FAIL)_R1_NO_VERDICT" in done
    assert "ZZR10RLQ_B_20000_DONE" in r.markers


def test_probe_without_done_line_is_a_failure_even_with_rc_0(w):
    r = run_queue(w, env={"STUB_PROBE_FAIL": "nodone"})
    assert r.rc == 30 and r.has("ZZR10RLQ_FAIL_A_s0") and not r.has("ZZR10RLQ_A_s0_DONE")
    assert r.scripts() == ["r10rl_inputs.py:bank-check", "r10rl_probe.py:"]


def test_parity_failure_is_a_failure(w):
    r = run_queue(w, env={"STUB_PROBE_FAIL": "parity"})
    assert r.rc == 30 and r.has("ZZR10RLQ_FAIL_A_s0") and "PARITY" in w.status_text()


def test_sample_with_the_wrong_token_count_is_a_failure(w):
    r = run_queue(w, env={"STUB_SAMPLE_N": "2000"})
    assert r.rc == 30 and "expected 2089" in w.status_text()


def test_done_count_must_equal_the_probes_own_token_count(w):
    r = run_queue(w, env={"STUB_DONE_N": "2088"})
    assert r.rc == 30 and "meta n_tokens=2089" in w.status_text()


def test_reader_without_its_row_is_a_failure(w):
    r = run_queue(w, env={"STUB_READ_NOROW": "1"})
    assert r.rc == 50 and r.has("ZZR10RLQ_FAIL_READ") and not r.has("ZZR10RLQ_DONE")


def test_gpu_time_cap_stops_and_is_resumable(w):
    r = run_queue(w, env={"R10RLQ_GPU_CAP_S": "2", "STUB_RUN_S": "6"}, timeout=120)
    assert r.rc == 22 and r.has("ZZR10RLQ_STOP_gpu_cap"), r.out
    spent = int((w.OUT / "state" / "gpu_seconds").read_text(encoding="utf-8"))
    assert spent >= 2
    r2 = run_queue(w, env={"R10RLQ_GPU_CAP_S": str(spent)})      # the cap counts the earlier attempt too
    assert r2.rc == 22 and r2.has("ZZR10RLQ_STOP_gpu_cap")
    r3 = run_queue(w, env={"R10RLQ_GPU_CAP_S": "10800"}, timeout=240)
    assert r3.rc == 0 and r3.has("ZZR10RLQ_DONE")


# ------------------------------------------------------------------------------------------------------------ resume
def test_resume_after_a_death_in_the_middle_of_step_7(w):
    r1 = run_queue(w, env={"STUB_DIE_AT": "10000"})
    assert r1.rc == 30 and r1.has("ZZR10RLQ_FAIL_B_10000") and r1.has("ZZR10RLQ_B_5000_DONE") and not r1.has("ZZR10RLQ_DONE")
    n_before = len(w.calls())
    assert (w.OUT / "pool" / ".stub_done").read_text(encoding="utf-8").strip() == "7000"
    r2 = run_queue(w)
    assert r2.rc == 0 and r2.has("ZZR10RLQ_DONE")
    new = w.calls()[n_before:]
    pool_tokens = [base(c["args"][c["args"].index("--tokens-file") + 1]) for c in new if c["script"] == "r10rl_probe.py"]
    assert pool_tokens == ["POOL_TOKENS_10000.json", "POOL_TOKENS_20000.json"], "5,000 is done and must not run again; 10,000 resumes"
    assert [c["script"] for c in new if c["script"] != "r10rl_probe.py"] == ["r10rl_probe_read.py"], "no bank-check, no run A, no control repeated"
    assert any(n.startswith("NOTE R8_LEGAL 10000 resume_from=7000") for n in w.notes()), w.notes()
    assert len(list((w.OUT / "log").glob("B_10000_a*.log"))) == 2, "each attempt keeps its own log"


def test_resume_after_a_kill_signal_in_the_middle_of_a_probe(w):
    r1 = run_queue(w, env={"STUB_SELF_TERM": "1", "STUB_HANG": "1"}, timeout=120)
    assert r1.rc == 143 and r1.has("ZZR10RLQ_END"), (r1.rc, r1.out)
    a = (w.S / "alive").read_text(encoding="utf-8")
    time.sleep(1.0)
    assert (w.S / "alive").read_text(encoding="utf-8") == a, "the probe must not outlive the script"
    assert not r1.has("ZZR10RLQ_A_s0_DONE")
    r2 = run_queue(w)
    assert r2.rc == 0 and r2.has("ZZR10RLQ_DONE")
    assert r2.scripts().count("r10rl_inputs.py:bank-check") == 1, "the bank-check ran once in the whole story"
    assert r2.scripts().count("r10rl_probe.py:") == 6, "killed A_s0, A_s0 again, A_s1, three pool launches"


def test_every_exit_path_releases_lock_and_token(w):
    """The invariants run inside run_queue for every test; this one names the three paths that matter most."""
    for env in ({"STUB_C1_S0": "FAIL"}, {"STUB_PROBE_FAIL": "nodone"}, {"STUB_BANK_RATE": "0.9"}):
        wd = World(w.base / ("w" + str(abs(hash(str(env))))))
        r = run_queue(wd, env=env)
        assert r.rc != 0
        wd.check_invariants()
        assert wd.events().count("acq") == 1 and wd.events().count("rel") == 1


# ------------------------------------------------------------------------------------------------------------ dry
def _dry_cmds(r):
    return [shlex.split(ln[len("DRY_CMD: "):]) for ln in r.out.splitlines() if ln.startswith("DRY_CMD: ")]


def test_dry_needs_no_go_file_writes_nothing_and_prints_parsable_commands(w, real, monkeypatch):
    w.GO.unlink()
    r = run_queue(w, args=("--dry",))
    assert r.rc == 0 and "ZZR10RLQ_DRY_END would_refuse=0" in r.out, r.out
    assert "INFO go file absent" in r.out
    assert not w.OUT.exists() and not w.STATUS.exists() and w.calls() == [] and not (w.S / "flock_calls").exists()
    cmds = _dry_cmds(r)
    assert len(cmds) == 11 and cmds[-1][0] == "(cd", "ten tool calls and the sha256 line"
    for c in cmds[:-1]:
        script = base(c[1])
        call = {"script": script, "args": c[2:]}
        if script == "r10rl_probe.py":
            call["args"] = [("TOK123" if a == "<TOKEN>" else a) for a in call["args"]]
        ns = parse_call(real, call, monkeypatch)
        assert ns is not None
    assert "<TOKEN>" in " ".join(" ".join(c) for c in cmds)


def test_dry_with_everything_busy_still_exits_cleanly(w):
    w.add_proc(9700, "bash", "/x/sup_refcv7.sh", "nt-r10bev-s0")
    w.add_proc(9701, "bash", "/x/thor_run_queue2.sh")
    r = run_queue(w, args=("--dry",))
    assert r.rc == 0 and "DRY_WAIT" in r.out and "9700:sup_refcv7.sh" in r.out and "9701:thor_run_queue2.sh" in r.out and "would_refuse=0" in r.out
    assert w.calls() == [] and not w.OUT.exists()


def test_dry_reports_s3(w):
    w.add_proc(9702, "bash", "/x/thor_run_queue3.sh", "arm:h0")
    r = run_queue(w, args=("--dry",))
    assert r.rc == 0 and "DRY_S3" in r.out and "ZZR10RLQ_S3_PRIORITY" in r.out


def test_dry_lists_every_refusal_in_one_run(w):
    w.GO.write_bytes(b"")
    (w.IN / "banked" / "r8sel_ema21837_R8_LEGAL.csv").write_text("changed\n", encoding="utf-8")
    wr(w.TREE / "COMMIT.txt", "1" * 40 + "\n")
    w.CK.write_text("other\n", encoding="utf-8")
    (w.NTD / "RIGS_A1.json").unlink()
    r = run_queue(w, args=("--dry",), env={"STUB_FREE_KB": "1000"})
    assert r.rc == 0
    for code in ("inputs_sha", "commit", "tree_sha", "ckpt_sha", "disk", "missing_input"):
        assert f"DRY_WOULD_REFUSE ZZR10RLQ_REFUSE_{code}" in r.out, code
    assert "would_refuse=6" in r.out
    assert w.calls() == []


# ------------------------------------------------------------------------------------------------------------ the files themselves
def test_files_have_lf_endings_and_parse():
    for p in (SCRIPT, ENVFILE, SCRIPT.parent / "thor_label_py.sh"):
        assert b"\r" not in p.read_bytes(), f"{p.name} has CR"
        assert subprocess.run([BASH, "-n", msys(p)], capture_output=True).returncode == 0


def test_env_defaults_are_the_real_thor_paths_and_the_card_pins():
    probe = f'. {msys(ENVFILE)}; echo "$NTD|$GO|$IN|$TREE|$CK|$PY|$GPU_LOCK|$STATUS|$COMMIT_PIN|$CK_SHA_PIN|$CFG_SHA_PIN|$EXPECT_HOLD|$GPU_CAP_S|$BANK_MAX|$PACE_SAMPLE_MAX|$PACE_POOL_MAX|$MIN_FREE_GB|$V2EP|$MCACHE_P|$R10CODE"'
    env = {k: v for k, v in os.environ.items() if not k.startswith("R10RLQ_")}
    out = subprocess.run([BASH, "-c", probe], env=env, capture_output=True, text=True, encoding="utf-8").stdout.strip().split("|")
    assert out == ["/home/nvidia/r8ns/nt", "/home/nvidia/r8ns/nt/GO_R10RL_STAGE0.txt", "/home/nvidia/r8ns/nt/r10rl_in", "/home/nvidia/r8ns/nt/r10rl_tree",
                   "/home/nvidia/r8ns/nt/runs/nt-a1x-cont-s0/ckpt_ema_21837.pt", "/home/nvidia/venvs/tanitad-train/bin/python", "/home/nvidia/refcv7_post/thor_gpu.lock",
                   "/home/nvidia/r8ns/podxfer/thor_r10rl.status", COMMIT, CARD_CK, CARD_CFG, "108", "10800", "0.5", "1.5", "0.4", "5",
                   "/home/nvidia/r8ns/nt/v2ep_a1", "/home/nvidia/r8ns/navtrain_full/metric_cache_navtrain", "/home/nvidia/r8ns/nt/r10_code"]
    assert CARD_CK in (KIT / "PREREG_R10RL_STAGE0.md").read_text(encoding="utf-8") and CARD_CFG in (KIT / "PREREG_R10RL_STAGE0_AMENDMENT1.md").read_text(encoding="utf-8")


def test_env_defaults_of_the_bridge_are_the_real_thor_paths():
    """The card once pinned the run's own config.json; the bridge refuses it. These are the files the banked reads opened (AMENDMENT 1)."""
    probe = f'. {msys(ENVFILE)}; printf "%s\\n" "$CFG" "$HOLD" "$INC" "$BATT" "$EVAL_KIT" "$OVERLAY" "$BRIDGE" "$R7CODE" "$ROAD" "$LABEL_PYTHON"'
    env = {k: v for k, v in os.environ.items() if not k.startswith("R10RLQ_")}
    out = subprocess.run([BASH, "-c", probe], env=env, capture_output=True, text=True, encoding="utf-8").stdout.split()
    n = "/home/nvidia/r8ns"
    inc = n + "/nt/r10rl_tree/FlyWheels/TanitAD_EvalFlyWheel/incoming"
    assert out[:9] == [n + "/ckpt/config.json", n + "/nt/R10RL_HOLD.txt", inc, n + "/code/batt", "/home/nvidia", n + "/overlay_scipy", n + "/code/pkg/code",
                       inc + "/2026-09-28-refcv7-standard-tests/navsim/code", inc + "/2026-09-23-refcv6-standard-tests/navsim/raw/inputs/road_plane_navhard_warmup_logs.json"]
    assert out[9].endswith("/thor_label_py.sh")


def test_gpu_time_used_in_earlier_attempts_counts(w):
    wr(w.OUT / "state" / "gpu_seconds", "10800\n")
    r = run_queue(w)
    assert r.rc == 22 and r.has("ZZR10RLQ_STOP_gpu_cap") and "already used" in w.status_text()
    assert w.calls() == [] and w.events() == []
