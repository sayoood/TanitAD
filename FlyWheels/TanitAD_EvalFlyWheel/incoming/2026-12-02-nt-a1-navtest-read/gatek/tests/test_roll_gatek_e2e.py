"""roll_gatek.sh run END TO END under git bash against STUB pod pieces: the real roll script -> the real gate_scale.py -> a stub ``refcv8_bridge`` /
``run_bridge8`` built on the real refc decoder (4 bev_wp gates = A1's) -> the post-gates.  Proves the scaling is REACHABLE from the caller (the flag is
passed, the loader hook is hit, the record is written and G1-checked by the shell) and that each way of losing it turns the roll RED.
NOT a pod run: the stubs replace the bridge, the GPU lock, the K0 controls and the flock; the real bridge's calls into ``load_refcv8`` are INHERITED
from gate_knockout.py's pod runs (X3)."""
import json
import os
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
BASH = r"C:\Program Files\Git\bin\bash.exe"
ROLL = os.path.join(ROOT, "pod", "roll_gatek.sh").replace("\\", "/")
GATES4 = [0.0742, -0.0507, -0.0238, 0.0561]
pytestmark = pytest.mark.skipif(not os.path.exists(BASH), reason="no git bash")

BRIDGE = '''
import os, sys
import torch
from tanitad.models import refc_bev_coupling as bevc
from tanitad.refs import refc
GATES4 = %r
def _decoder():
    torch.manual_seed(0)
    cfg = refc.DecoderConfig(d=16, n_heads=2, layers=4, ff_mult=2, aux_hidden=16, diffusion_steps=2)
    dec = refc.AnchoredDiffusionDecoder(feat_dim=12, n_steps=8, d_meas=4, d_ctx=4, tac_latent_dim=4, anchors=torch.randn(5, 8, 2), cfg=cfg,
                                        hierarchy=False, graft_maneuver=False, graft_target_latent=False, grounded_selector=False)
    dec.attach_bev_coupling(bevc.BEVCouplingConfig(enable=True), d_bev=6)
    with torch.no_grad():
        for ly, g in zip(dec.layers, GATES4):
            ly.bev_wp.gate.fill_(g)
    return dec.eval()
def load_refcv8(ckpt, config, device="cpu", precision="auto"):
    return (_decoder(), "cfg", "args", "rec", "meta")
''' % (GATES4,)

RB8 = '''
import json, os, sys
import refcv8_bridge as B
def main(argv):
    mode = os.environ.get("STUB_MODE", "ok")
    a = lambda f: argv[argv.index(f) + 1]
    out, arms = a("--out"), a("--arms").split(",")
    toks = json.load(open(a("--tokens-file")))["tokens"]
    os.makedirs(out, exist_ok=True)
    for arm in arms:
        if mode != "noload":
            m = B.load_refcv8(a("--ckpt"), a("--config"), "cpu", "auto")[0]
            gates = [p for n, p in m.named_parameters() if n.endswith("bev_wp.gate")]
            g = [float(p) for p in gates]
            if mode == "reload":                      # a later reload silently undoes the scaling
                import torch
                with torch.no_grad():
                    for p, v in zip(gates, %r):
                        p.fill_(v)
        else:
            g = [0.0]
        json.dump({"partial": False, "n_cv_standin_rows": 0, "n_missing": 0, "n_rows": len(toks) - (1 if mode == "short" else 0)},
                  open(os.path.join(out, "seam_%%s.manifest.json" %% arm), "w"))
        open(os.path.join(out, "seam_%%s.npz" %% arm), "wb").write(b"x")
        with open(os.path.join(out, "rows_%%s.jsonl" %% arm), "w") as f:
            for t in toks:
                f.write(json.dumps({"token": t, "source": "refcv8", "poses": [[sum(g)]], "knots": [[sum(g)]]}) + "\\n")
    return 0
''' % (GATES4,)

WRAP = '''
import sys
sys.path.insert(0, sys.argv[1])
import run_bridge8
sys.exit(run_bridge8.main(sys.argv[3:]))
'''

CUDA = '''
import json, sys
json.dump({"K0_pass": True, "KD_pass": False}, open(sys.argv[2], "w"))
'''

GPULOCK = '''
def acquire(name, n, log=None):
    return "TOKEN"
def release(tok):
    return None
'''


def _fwd(p):
    return str(p).replace("\\", "/")


@pytest.fixture()
def pod(tmp_path):
    t = tmp_path
    for d in ("T", "P/code", "r7", "x23", "gk"):
        (t / d).mkdir(parents=True)
    (t / "P/code/refcv8_bridge.py").write_text(BRIDGE, encoding="utf-8")
    (t / "P/code/run_bridge8.py").write_text(RB8, encoding="utf-8")
    (t / "T/r8ns_bridge_wrap.py").write_text(WRAP, encoding="utf-8")
    (t / "T/r8ns_cuda_controls.py").write_text(CUDA, encoding="utf-8")
    (t / "r7/gpu_lock.py").write_text(GPULOCK, encoding="utf-8")
    (t / "gk/gate_scale.py").write_bytes(open(os.path.join(ROOT, "code", "gate_scale.py"), "rb").read())
    (t / "ckpt.pt").write_bytes(b"not a checkpoint")
    (t / "cfg.json").write_text("{}")
    toks = [f"tok{i:02d}" for i in range(20)]
    (t / "tokens.json").write_text(json.dumps({"tokens": toks}))
    (t / "env.sh").write_text(f"""
T={_fwd(t)}/T; P={_fwd(t)}/P; PY={_fwd(sys.executable)}; CFG={_fwd(t)}/cfg.json; SAMPLE={_fwd(t)}/tokens.json
SAMPLE_INP=none; SAMPLE_BANK=none; SAMPLE_LOGS=none; ROAD=none; X23={_fwd(t)}/x23; R7CODE={_fwd(t)}/r7
x2x3_gpu_protocol() {{ :; }}
""")
    return t


def roll(pod, tag, k, mode="ok", arms="R8_LEGAL,R8_LEGAL_s1"):
    env = dict(os.environ, X2X3ENV=_fwd(pod / "env.sh"), GKK=_fwd(pod / "gk"), STUB_MODE=mode, MSYS_NO_PATHCONV="1")
    r = subprocess.run([BASH, ROLL, tag, _fwd(pod / "ckpt.pt"), arms, str(k), _fwd(pod / "tokens.json")], capture_output=True, text=True,
                       encoding="utf-8", env=env, cwd=str(pod), timeout=300)
    return r, pod / "x23" / "sample" / tag / "bridge"


def test_scaled_roll_is_reachable_g1_checked_and_marks_ready(pod):
    r, br = roll(pod, "gk2", 2)
    assert "ZZGKREC_PASS gk2 k=2" in r.stdout and "ZZGROLLED_gk2_R8_LEGAL" in r.stdout and "ZZGROLLED_gk2_R8_LEGAL_s1" in r.stdout, r.stdout + r.stderr
    rec = json.loads((br / "gatek_record.json").read_text())
    assert rec["k"] == 2.0 and rec["g1_pass"] and rec["n_loads"] == 2 and rec["all_loads_identical"] and rec["n_gates"] == 4
    after = [v[0] for v in rec["gates_after"].values()]
    assert after == [g * 2.0 for g in [float(__import__("numpy").float32(x)) for x in GATES4]]
    assert (br / "READY_R8_LEGAL").exists() and (br / "READY_R8_LEGAL_s1").exists()


def test_plain_and_k1_rows_are_identical_and_k2_differs(pod):
    rp, bp = roll(pod, "plain", "plain")
    assert "ZZGROLLED_plain_R8_LEGAL" in rp.stdout and "ZZGKREC" not in rp.stdout
    r1, b1 = roll(pod, "k1", 1)
    r2, b2 = roll(pod, "k2", 2)
    plain = (pod / "x23/sample/plain/bridge/rows_R8_LEGAL.jsonl").read_text()
    assert not (pod / "x23/sample/plain/bridge/gatek_record.json").exists()
    assert (b1 / "rows_R8_LEGAL.jsonl").read_text() == plain, "the k = 1 wrapper is not bit-identical to the plain roll"
    assert (b2 / "rows_R8_LEGAL.jsonl").read_text() != plain, "k = 2 rows equal the plain rows: the knob is invisible"


def test_gate_edit_undone_during_the_roll_is_refused(pod):
    r, br = roll(pod, "gkr", 2, mode="reload")
    assert "ZZREFUSE_G1_record_gkr" in r.stdout and "ZZGROLLED" not in r.stdout
    assert not (br / "READY_R8_LEGAL").exists()


def test_harness_that_never_loads_the_model_is_refused(pod):
    r, br = roll(pod, "gkn", 2, mode="noload")
    assert "ZZREFUSE" in r.stdout and "ZZGROLLED" not in r.stdout and not (br / "READY_R8_LEGAL").exists()


def test_short_manifest_is_refused_by_the_post_gate(pod):
    r, br = roll(pod, "gks", 2, mode="short")
    assert "ZZREFUSE_post_gate_gks_R8_LEGAL" in r.stdout and "ZZGROLLED" not in r.stdout


def test_bad_k_is_refused_before_any_work(pod):
    for k in ("0", "-1", "abc", "nan"):
        r, br = roll(pod, "gkb", k)
        assert "ZZREFUSE_bad_K" in r.stdout and "ZZGROLLED" not in r.stdout and not (br / "gatek_record.json").exists(), (k, r.stdout)
