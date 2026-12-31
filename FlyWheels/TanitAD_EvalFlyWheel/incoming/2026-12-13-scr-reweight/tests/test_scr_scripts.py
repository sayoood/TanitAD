"""SCR-REWEIGHT script tests: the derivation is current and refuses a drifted source (RED), every pod script parses, no script of the kit can write a go file, and the two
runners' DRY mode runs against a STUB pod tree (a local copy of the scripts with /workspace/r8ns rewritten to a temp dir): launchable = `ZZDRY_END would_refuse=0`, and
every refusal of the card (no go, unsealed card, wrong md5, changed scoring path, stage A not PASS, weights not pinned) is counted when its file is removed."""
import hashlib
import os
import re
import shutil
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
KIT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(KIT, "code"))
import build_scr_scripts as B  # noqa: E402

BASH = shutil.which("bash")
FANHEAD = B.DEF_FANHEAD


def _read(p):
    return open(p, encoding="utf-8", newline="").read()


# ---------------------------------------------------------------------------------------------------------------- the derivation
def test_derived_files_equal_the_rederivation():
    assert B.main([]) == 0


def test_derivation_sources_are_blob_pinned():
    import json
    rec = json.load(open(os.path.join(KIT, "SOURCES.json")))
    for dst, r in rec.items():
        which, rel = r["source"].split("/", 1)
        base = {"fanhead": B.DEF_FANHEAD, "attr": B.DEF_ATTR}[which]
        assert B.blob(open(os.path.join(base, rel), "rb").read()) == r["source_blob"], f"{dst}: its source changed since the derivation"
        assert r["n_edits"] == len(r["edits"]) >= 5 - 1


def test_derivation_red_arm_a_missing_edit_target_refuses(monkeypatch):
    bad = list(B.ROLL_EDITS)
    bad[0] = (bad[0][0], "THIS TEXT IS NOT IN THE SOURCE", bad[0][2])
    monkeypatch.setattr(B, "OUTS", [("fanhead", "pod/roll_fan.sh", bad, "pod/roll_scr.sh")])
    with pytest.raises(SystemExit, match="occurs 0 times"):
        B.derive({"fanhead": B.DEF_FANHEAD, "attr": B.DEF_ATTR})


def test_derivation_red_arm_an_ambiguous_edit_target_refuses(monkeypatch):
    bad = [("dup", "echo", "echo")]                           # `echo` occurs many times in roll_fan.sh
    monkeypatch.setattr(B, "OUTS", [("fanhead", "pod/roll_fan.sh", bad, "pod/roll_scr.sh")])
    with pytest.raises(SystemExit, match="times"):
        B.derive({"fanhead": B.DEF_FANHEAD, "attr": B.DEF_ATTR})


def test_dump_tap_has_the_scr_keys_and_i5():
    t = _read(os.path.join(KIT, "code", "fan_dump_scr.py"))
    assert '"sel_score_v3", "r10_term_logits")' in t and "_check_i5(row, sel, tok)" in t and "TANITAD_R10_EVAL_RANK" in t
    compile(t, "fan_dump_scr.py", "exec")


def test_dump_tap_i5_catches_a_pick_that_is_not_the_blended_argmax(monkeypatch):
    import numpy as np
    import fan_dump_scr as F
    monkeypatch.setenv("TANITAD_R10_EVAL_RANK", "blended")
    key = np.array([0.1, 0.9, 0.5], np.float32)
    row = {"sel_score_v3": key}
    F._check_i5(row, 1, "t")                                   # argmax = 1: fine
    with pytest.raises(F.DumpRefused, match="I5"):
        F._check_i5(row, 2, "t")                               # RED: the emitted pick is not the dumped key's argmax
    monkeypatch.setenv("TANITAD_R10_EVAL_RANK", "heads")
    with pytest.raises(F.DumpRefused, match="BLENDED|blended"):
        F._check_i5(row, 1, "t")                               # RED: any rank mode but blended


# ---------------------------------------------------------------------------------------------------------------- static properties of every shipped script
SCRIPTS = ["pod/roll_scr.sh", "pod/roll_scr_nt.sh", "pod/pod_scr_dump.sh", "pod/pod_scr_confirm.sh"]


@pytest.mark.skipif(BASH is None, reason="no bash")
@pytest.mark.parametrize("rel", SCRIPTS)
def test_script_parses(rel):
    assert subprocess.run([BASH, "-n", os.path.join(KIT, rel)], capture_output=True, text=True, encoding="utf-8", errors="replace").returncode == 0


def test_no_script_writes_a_go_file():
    """The go files are the MM's. Nothing in the kit may redirect into, touch, tee, cp or mv onto a GO_* / SCR_CONFIRM_PIN / sha256 pin file."""
    pat = re.compile(r"(>|>>|touch|tee|cp|mv|install|dd of=)\s*[^\n;|&]*(GO_SCRRW|SCR_GO|SCR_CONFIRM_PIN|WPIN|\.sha256\.txt)")
    for root, _, fs in os.walk(KIT):
        if "_ref" in root or "__pycache__" in root:
            continue
        for f in fs:
            if f.endswith((".sh", ".py")) and f != "test_scr_scripts.py":
                for ln, line in enumerate(_read(os.path.join(root, f)).splitlines(), 1):
                    s = line.strip()
                    if s.startswith("#") or s.startswith('"""'):
                        continue
                    assert not pat.search(line), f"{f}:{ln} writes a go / pin file: {line.strip()[:120]}"
    for f in ("scr_core.py",):                                   # python writers: open(..., 'w') on a go path
        t = _read(os.path.join(KIT, "code", f))
        assert not re.search(r"open\([^)]*(go_file|GO_)[^)]*['\"][wa]", t)


def test_navtest_scripts_require_the_go_and_the_card():
    for rel in ("pod/pod_scr_confirm.sh", "pod/roll_scr_nt.sh"):
        t = _read(os.path.join(KIT, rel))
        assert "GO_SCRRW_CONFIRM.txt" in t and ("ZZREFUSE_no_go" in t)
    t = _read(os.path.join(KIT, "pod", "roll_scr_nt.sh"))
    assert "|| [ $MODE = SMOKE20 ]" not in t                      # the navtest SMOKE20 reads navtest tokens: it needs the go too
    t = _read(os.path.join(KIT, "pod", "pod_scr_confirm.sh"))
    assert "ZZREFUSE_weights_not_pinned" in t and "ZZREFUSE_stage_a_not_pass" in t and "ZZREFUSE_card_not_sealed" in t


def test_no_script_launches_on_import_or_deletes_outside_its_dirs():
    for rel in SCRIPTS:
        t = _read(os.path.join(KIT, rel))
        assert not re.search(r"\brm\s+-rf?\b", t) or rel.endswith("roll_scr.sh")     # the derived roll scripts carry no rm except their own tmp
        assert "git push" not in t and "git commit" not in t


# ---------------------------------------------------------------------------------------------------------------- DRY runs against a stub pod tree
STUB_ENV = """# stub of r10_env_attr.sh for the local DRY test: just the names the runners read
R={ws}/r8ns; C=$R/code; P=$C/pkg; T=$C/thor; NX=$C/navtest_read; N=$R/navtrain; NT=$R/navtest; X=$R/navtest_read
NTD=$R/nt; X23=$NTD/r10read/r10scr_attr; PY=python
SAMPLE=$N/NAVTRAIN_SAMPLE_TOKENS.json; SAMPLE_INP=$N/inputs/navtrain_sample_inputs.json.gz; SAMPLE_BANK=$N/frame_bank; SAMPLE_LOGS=$N/navsim_logs/trainval
R10RUN=$NTD/runs/nt-r10scr-s0; R10TREE=$C/tree_r10_r10scr_3ef9b2a93ecb_attr; R10_TREE_COMMIT=3ef9b2a93ecb; CFG=$R10RUN/config.json
K=$R/x2x3kit/r10
export TANITAD_R10_EVAL_RANK=blended
x2x3_gpu_protocol() {{ :; }}
"""


def _w(p, text="x\n"):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    open(p, "w", encoding="utf-8", newline="\n").write(text)


def _stub(tmp, which):
    ws = str(tmp).replace("\\", "/")
    wsm = "/" + ws[0].lower() + ws[2:]                      # the same directory in MSYS form: PATH entries and `=` tests inside bash need it (a `C:` breaks PATH)
    r8 = f"{ws}/r8ns"
    r8m = f"{wsm}/r8ns"
    pk = f"{r8}/x2x3kit"
    fhk = f"{pk}/scrrw"
    ntd = f"{r8}/nt"
    ckpt = f"{ntd}/runs/nt-r10scr-s0/ckpt_ema_21837.pt"
    open(ckpt, "wb") if False else None
    _w(ckpt, "stub checkpoint bytes\n")
    md5 = hashlib.md5(open(ckpt, "rb").read()).hexdigest()
    # real common helpers, paths rewritten, env stubbed
    common = _read(os.path.join(B.DEF_ATTR, "pod", "pod_common_r10attr.sh")).replace("/workspace/r8ns", r8m)
    common = re.sub(r"^\. \$K/r10_env_attr\.sh$", "[ -f $K/r10_env_attr.sh ] && . $K/r10_env_attr.sh", common, flags=re.M)
    _w(f"{pk}/r10/pod_common_r10attr.sh", common)
    _w(f"{pk}/r10/r10_env_attr.sh", STUB_ENV.format(ws=wsm))
    _w(f"{r8}/syspy/bin/python3", '#!/bin/bash\necho "VERS 1.26.4 2.1.4 stub"\n')
    _w(f"{r8}/syspy/verify.py")
    os.chmod(f"{r8}/syspy/bin/python3", 0o755)
    nv = f"{wsm}/nvpy"
    _w(f"{ws}/nvpy", "#!/bin/bash\nexit 0\n")
    os.chmod(f"{ws}/nvpy", 0o755)
    # kit files on the "pod"
    for f in ("pod/pod_scr_dump.sh", "pod/pod_scr_confirm.sh", "pod/roll_scr.sh", "pod/roll_scr_nt.sh", "code/scr_core.py", "code/fan_dump_scr.py"):
        txt = _read(os.path.join(KIT, f)).replace("/workspace/r8ns", r8m)
        if f.endswith(("pod_scr_dump.sh", "pod_scr_confirm.sh")):
            assert "R10_MD5_PIN=d82a1befde0d9ffe67092ed1aaefc850" in txt
            txt = txt.replace("R10_MD5_PIN=d82a1befde0d9ffe67092ed1aaefc850", f"R10_MD5_PIN={md5}")        # test-only rewrite of the COPY (the stub ckpt's md5)
        _w(f"{fhk}/{os.path.basename(f)}", txt)
    shutil.copy(os.path.join(FANHEAD, "code", "fan_headroom.py"), f"{fhk}/fan_headroom.py")
    os.makedirs(f"{fhk}/refe", exist_ok=True)
    card = f"{fhk}/PREREG_SCR_REWEIGHT.md"
    _w(card, "sealed stub card\n")
    _w(f"{fhk}/PREREG_SCR_REWEIGHT.sha256.txt", hashlib.sha256(open(card, "rb").read()).hexdigest() + "  PREREG_SCR_REWEIGHT.md\n")
    _w(f"{pk}/r10/r10_md5_r10scr.txt", f"{md5}  {ckpt}\n")
    _w(f"{pk}/x2x3/x3_identity_check.py")
    for p in (f"{r8}/navtrain/NAVTRAIN_SAMPLE_TOKENS.json", f"{r8}/navtrain/inputs/navtrain_sample_inputs.json.gz", f"{r8}/navtrain/nsexp/r8sel_navtrain/metric_cache_navtrain_sample/x",
              f"{r8}/code/tree/taniteval/taniteval/bench/navsim/bridge.py", f"{r8}/code/tree/taniteval/adapters/navsim_ci.py",
              f"{r8}/code/tree_r10_r10scr_3ef9b2a93ecb_attr/TREE_COMMIT.txt", f"{r8}/navtest/inputs/navtest_inputs.json.gz", f"{r8}/navtest_read/prep/G1_CHECK.json",
              f"{ntd}/r10read/r10scr_attr/r10_reach_attr.json", f"{ntd}/r10read/r10scr_attr/eq_a1xc/EQ_A1XC.json"):
        _w(p, '{"verdict": "PASS"}\n' if p.endswith(".json") and "r10" in p and "attr" in p else "x\n")
    for s in ("R8_LEGAL", "R8_LEGAL_s1"):
        _w(f"{ntd}/r10read/r10scr_attr/navtest/ra/scores_navtest/r8nt_ra_{s}/r8nt_ra_{s}.csv")
    go = f"{ntd}/GO_SCRRW.txt"
    go2 = f"{ntd}/GO_SCRRW_CONFIRM.txt"
    _w(go, "PI go (stub)\n")
    _w(go2, "PI go (stub)\n")
    w = f"{fhk}/weights_frozen.json"
    _w(w, '{"w": [3.0]}\n')
    _w(f"{fhk}/SCR_CONFIRM_PIN.txt", hashlib.sha256(open(w, "rb").read()).hexdigest() + "\n")
    _w(f"{fhk}/SCR_FIT_VERDICT.json", '{"outcome": "PASS"}\n')
    return {"ws": ws, "fhk": fhk, "fhkm": f"{r8m}/x2x3kit/scrrw", "ntd": ntd, "nv": nv, "go": go, "go2": go2, "ckpt": ckpt, "card": card, "w": w}


def _dry(s, which):
    env = dict(os.environ, NV_PY=s["nv"])
    r = subprocess.run([BASH, f"{s['fhkm']}/{which}", "--dry"], capture_output=True, text=True, encoding="utf-8", errors="replace", env=env, timeout=120)
    m = re.search(r"ZZDRY_END would_refuse=(\d+)", r.stdout)
    return (int(m.group(1)) if m else None), r.stdout + r.stderr


@pytest.mark.skipif(BASH is None, reason="no bash")
@pytest.mark.parametrize("which", ["pod_scr_dump.sh", "pod_scr_confirm.sh"])
def test_dry_run_is_launchable_on_a_complete_stub_pod(tmp_path, which):
    s = _stub(tmp_path, which)
    n, out = _dry(s, which)
    assert n == 0, out[-3000:]
    assert "DRY_CMD" in out and "ZZDRY_END would_refuse=0" in out
    assert not os.path.exists(f"{s['ntd']}/r10read/scr_reweight/pod_scr_dump.done")      # dry created no stage marker / output


@pytest.mark.skipif(BASH is None, reason="no bash")
@pytest.mark.parametrize("which,removal,marker", [
    ("pod_scr_dump.sh", lambda s: os.remove(s["go"]), "ZZREFUSE_no_go"),
    ("pod_scr_dump.sh", lambda s: os.remove(f"{s['fhk']}/PREREG_SCR_REWEIGHT.sha256.txt"), "ZZREFUSE_card_not_sealed"),
    ("pod_scr_dump.sh", lambda s: open(s["card"], "a").write("edited after sealing\n"), "ZZREFUSE_card_not_sealed"),
    ("pod_scr_dump.sh", lambda s: open(s["ckpt"], "a").write("tamper\n"), "ZZREFUSE_ckpt_md5"),
    ("pod_scr_dump.sh", lambda s: open(f"{s['fhk']}/fan_headroom.py", "a").write("# changed scoring path\n"), "ZZREFUSE_scoring_path_changed"),
    ("pod_scr_dump.sh", lambda s: os.remove(f"{s['ntd']}/r10read/r10scr_attr/eq_a1xc/EQ_A1XC.json"), "ZZREFUSE_attr_records_not_pass"),
    ("pod_scr_confirm.sh", lambda s: os.remove(s["go2"]), "ZZREFUSE_no_go"),
    ("pod_scr_confirm.sh", lambda s: os.remove(f"{s['fhk']}/SCR_CONFIRM_PIN.txt"), "ZZREFUSE_weights_not_pinned"),
    ("pod_scr_confirm.sh", lambda s: open(s["w"], "a").write("tamper"), "ZZREFUSE_weights_not_pinned"),
    ("pod_scr_confirm.sh", lambda s: open(f"{s['fhk']}/SCR_FIT_VERDICT.json", "w").write('{"outcome": "NULL"}\n'), "ZZREFUSE_stage_a_not_pass"),
    ("pod_scr_confirm.sh", lambda s: os.remove(f"{s['ntd']}/r10read/r10scr_attr/navtest/ra/scores_navtest/r8nt_ra_R8_LEGAL/r8nt_ra_R8_LEGAL.csv"), "ZZREFUSE_missing_banked_attr_scores"),
])
def test_dry_run_counts_each_refusal(tmp_path, which, removal, marker):
    s = _stub(tmp_path, which)
    removal(s)
    n, out = _dry(s, which)
    assert n is not None and n >= 1 and marker in out, out[-2500:]


@pytest.mark.skipif(BASH is None, reason="no bash")
def test_live_confirm_refuses_without_go_and_exits_before_any_work(tmp_path):
    """Not a dry run: the real (non-dry) runner with the go file missing must print the refusal, exit non-zero and create no marker."""
    s = _stub(tmp_path, "pod_scr_confirm.sh")
    os.remove(s["go2"])
    env = dict(os.environ, NV_PY=s["nv"])
    r = subprocess.run([BASH, f"{s['fhkm']}/pod_scr_confirm.sh"], capture_output=True, text=True, encoding="utf-8", errors="replace", env=env, timeout=120)
    assert r.returncode == 10 and "ZZREFUSE_no_go" in r.stdout
    assert not os.path.exists(f"{s['ntd']}/r10read/scr_reweight/stage")
