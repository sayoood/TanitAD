"""read_chain.py (MM 2026-12-04): the L7-NS-2 READ, fired by itself when the inputs exist (no model turn polls).
Waits for S6b.DONE (bank scored, K7 pass) and S7.DONE (dev-box sample evaluation set), then, sequentially (dev-box RAM is shared):
 (order since 05:00Z: R3 first, as soon as S6b is done; then R1 + R2 once S7 is done)
 R1  DECIDING read, --evaluation-set devbox (K5 routed the decision to the dev box): bank = the 4060 bank fans/q + dev-box bank scores; sample = the 4060 sample
     fans/q at s0 (S5) and s1 (S7) + scores from the DEV-BOX sample metric cache (S7); --devsample-coverage controls/DEVSAMPLE_coverage.json  -> W/read_devbox
 R2  the four families on R1's training-seed-0 picks, s0 + s1 (devfam/devfam.py, CPU)                                                 -> W/read_devbox/families
 R3  REPORTED (not deciding) read, --evaluation-set pod: the banked E-NS-HEAD pod sample fans/scores + the pod q dumps (L7-NS-1's inputs) -> W/read_pod
Each step: marker R.<step>.done; any failure -> READ.FAILED (the chain watcher exits on it). READ.DONE at the end. The prereg sha256 is checked first.
Usage: python launch.py read_chain.py"""
import hashlib
import json
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *  # noqa

NAME = "read_chain"
PREREG = X2 + "/l7ns2_prereg/PREREG_L7NS2_TRAINBANK.md"
PREREG_SHA256_PREFIX = "5196a88f"                    # sealed + landed e8fad612
READ = BUILD + "/code/l7ns2_rerank.py"
DEVFAM = BUILD + "/devfam/devfam.py"
FH = X2 + "/fanhead_out/workspace/r8ns/nt/x2x3/fanhead"
L1 = X2 + "/l7ns1_out/workspace/r8ns/nt/x2x3/l7ns1/roll_l7q12478/bridge"
COMMON_ARGS = ["--bank-fan", W + "/fans/bank/fan_R8_LEGAL.npz", "--bank-q", W + "/fans/bank/q_R8_LEGAL.npz", "--bank-scores", W + "/scores_bank",
               "--bank-tokens", BUILD + "/trainbank/TRAINBANK_TOKENS.json", "--bank-check-tokens", BUILD + "/trainbank/TRAINBANK_CHECK_TOKENS.json",
               "--tokens-json", X2 + "/l7ns0_build/inputs/NAVTRAIN_SAMPLE_TOKENS.json", "--navsim-ci", "E:/Projects/TanitAD/taniteval/adapters/navsim_ci.py",
               "--controls-dir", W + "/controls", "--l7ns1-picks", X2 + "/l7ns1_build/out", "--prereg", PREREG]
SETS = {
    "devbox": ["--fan-s0", W + "/fans/sample/fan_R8_LEGAL.npz", "--fan-s1", W + "/fans/sample_s1/fan_R8_LEGAL_s1.npz",
               "--q-s0", W + "/fans/sample/q_R8_LEGAL.npz", "--q-s1", W + "/fans/sample_s1/q_R8_LEGAL_s1.npz",
               "--scores-s0", W + "/scores_devsample_s0", "--scores-s1", W + "/scores_devsample_s1",
               "--evaluation-set", "devbox", "--devsample-coverage", W + "/controls/DEVSAMPLE_coverage.json", "--out", W + "/read_devbox"],
    "pod": ["--fan-s0", FH + "/roll_fh12478/bridge/fan_R8_LEGAL.npz", "--fan-s1", FH + "/roll_fh12478/bridge/fan_R8_LEGAL_s1.npz",
            "--q-s0", L1 + "/q_R8_LEGAL.npz", "--q-s1", L1 + "/q_R8_LEGAL_s1.npz", "--scores-s0", FH + "/scores_s0", "--scores-s1", FH + "/scores_s1",
            "--evaluation-set", "pod", "--out", W + "/read_pod"],
}
STOP_MARKERS = ("S4.FAILED", "S6b.K7_FAILED", "S7.FAILED", "CHAIN.STOPPED", "STOPPED_C_LOW")


def fail(why, rc):
    marker("READ.FAILED", why)
    status(f"READ FAILED: {why}")
    sys.exit(rc)


def wait_inputs(needs, max_h=72.0):
    t0 = time.time()
    while not all(has(n) for n in needs):
        bad = [m for m in STOP_MARKERS if has(m)]
        if bad:
            fail(f"upstream stopped: {bad}", 50)
        if time.time() - t0 > max_h * 3600:
            fail(f"inputs {needs} not ready in {max_h} h", 51)
        status(f"READ waiting: " + " ".join(f"{n}={has(n)}" for n in needs))
        time.sleep(120)


def wait_mem(need_commit=10.0, need_avail=4.0, max_h=6.0):
    t0 = time.time()
    while True:
        a, c = mem_gb()
        if a >= need_avail and c >= need_commit:
            return a, c
        if time.time() - t0 > max_h * 3600:
            fail(f"memory gate timeout avail {a:.1f} commit {c:.1f}", 52)
        status(f"READ waiting for memory: avail {a:.1f} GB (>= {need_avail}), commit {c:.1f} GB (>= {need_commit})")
        time.sleep(60)


def run_read(which):
    step = f"R.{which}.done"
    if has(step):
        return
    a, c = wait_mem()
    out = SETS[which][-1]
    os.makedirs(out, exist_ok=True)
    log(f"read {which} start: avail {a:.1f} GB commit {c:.1f} GB -> {out}", NAME)
    status(f"READ {which} running (HGB fits; ~2-3 h ESTIMATED)")
    t0 = time.time()
    with open(out + "/read.log", "ab") as lf:
        rc = subprocess.run([PY, "-u", READ] + COMMON_ARGS + SETS[which], stdin=subprocess.DEVNULL, stdout=lf, stderr=subprocess.STDOUT,
                            cwd=BUILD + "/code", env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1", CUDA_VISIBLE_DEVICES="-1"), timeout=30 * 3600).returncode
    v = json.load(open(out + "/L7NS2_VERDICT.json", encoding="utf-8")) if os.path.exists(out + "/L7NS2_VERDICT.json") else {}
    line = f"read {which} rc={rc} wall {time.time() - t0:.0f}s outcome={v.get('outcome')} status={v.get('outcome_status')} failing={v.get('failing_controls')}"
    log(line, NAME)
    ok = rc == 0 and (v.get("outcome_status") == ("DRAWN" if which == "devbox" else "REPORTED_NOT_DECIDING_K5_DEVBOX"))
    if not ok:
        fail(line[:300], 53)
    marker(step, line[:300])


def run_fam():
    if has("R.devbox_fam.done"):
        return
    out = W + "/read_devbox/families"
    os.makedirs(out, exist_ok=True)
    rc, txt = sh([PY, DEVFAM, "--py", PY, "--picks-dir", W + "/read_devbox", "--out-dir", out, "--seeds", "s0,s1"], NAME, timeout=3600,
                 env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1", CUDA_VISIBLE_DEVICES="-1"), cwd=BUILD + "/devfam")
    have = [sd for sd in ("s0", "s1") if os.path.exists(f"{out}/families_l7ns2_minus_own_{sd}.json")]
    log(f"families rc={rc} have={have}: {txt[-300:]}", NAME)
    if rc != 0 or len(have) != 2:
        fail(f"families rc={rc} have={have}", 54)
    marker("R.devbox_fam.done", f"families {have}")


def main():
    if has("READ.DONE"):
        return
    h = hashlib.sha256(open(PREREG, "rb").read()).hexdigest()
    if not h.startswith(PREREG_SHA256_PREFIX):
        fail(f"prereg sha256 {h[:12]} != sealed {PREREG_SHA256_PREFIX}", 55)
    # MM 2026-12-04 05:00Z: the 4060 is held by another session's 2,000-step training (measured ~113 s/step), so S7's seed-1 dump can be days away.
    # The REPORTED pod read needs only the bank (S6b) and runs first; the DECIDING dev-box read waits for S7.
    wait_inputs(["S6b.DONE"])
    run_read("pod")
    wait_inputs(["S6b.DONE", "S7.DONE"])
    run_read("devbox")
    run_fam()
    marker("READ.DONE", "devbox (deciding) + families + pod (reported)")
    status("READ DONE")


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception as e:  # noqa: BLE001
        fail(f"exception {e!r}"[:300], 70)
