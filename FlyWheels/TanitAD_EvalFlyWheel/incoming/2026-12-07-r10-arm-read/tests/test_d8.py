"""MM ruling D8 (2026-12-10): each R10 arm is read with ITS OWN config and ITS OWN launch-commit code tree, plus the EQ-A1XC control.
CPU, dev box. The pod scripts are exercised in a FAKE POD: copies of the scripts with /workspace and /home/nvidia rewritten into a tmp dir, a fake python3 shim and
a fake `$PY` that only answers for r10_reach.py. Every refusal has a RED arm; nothing here touches the real pod, Thor or any path outside tmp_path."""
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys

import pytest

import eq_a1xc as EQ
import r10_reach as RR

KIT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
EXP = os.environ.get("R10_EXPORT", "")
INC = os.path.join(EXP, "FlyWheels", "TanitAD_EvalFlyWheel", "incoming") if EXP else ""
X2X3_ENV = os.path.join(INC, "2026-12-02-nt-a1-navtest-read", "code", "x2x3_env.sh")
SCR_COMMIT = "3ef9b2a93ecbc6a1161a55871390ab32ad2e0f0e"
PY = sys.executable.replace("\\", "/")


def _bash():
    for c in ("C:/Program Files/Git/bin/bash.exe", "C:/Program Files/Git/usr/bin/bash.exe"):
        if os.path.exists(c):
            return c
    return shutil.which("bash")


BASH = _bash()
need_bash = pytest.mark.skipif(not BASH or not os.path.exists(X2X3_ENV), reason="git-bash or the A1 x2x3_env.sh (R10_EXPORT) not found")


# --------------------------------------------------------------------------------------------------------------------------------------------------------
# the fake pod
# --------------------------------------------------------------------------------------------------------------------------------------------------------
def _io(p):
    """MSYS '/c/x' -> 'C:/x' for Python file IO (the scripts see the MSYS form: `command -v python3` prints it, and the shim check compares strings)."""
    return re.sub(r"^/([a-zA-Z])/", lambda m: m.group(1).upper() + ":/", p)


class Pod:
    def __init__(self, root):
        r = str(root).replace("\\", "/")
        self.root = re.sub(r"^([A-Za-z]):/", lambda m: "/" + m.group(1).lower() + "/", r)
        self.w = f"{self.root}/workspace"
        self.h = f"{self.root}/home/nvidia"
        self.K = f"{self.w}/r8ns/x2x3kit/r10"
        os.makedirs(_io(self.K), exist_ok=True)
        os.makedirs(_io(f"{self.w}/r8ns/x2x3kit/x2x3"), exist_ok=True)
        self.rw(X2X3_ENV, f"{self.w}/r8ns/x2x3kit/x2x3/x2x3_env.sh")
        for f in ("r10_env.sh", "pod_common_r10.sh", "pod_r10_nt.sh", "pod_r10_eq.sh"):
            self.rw(os.path.join(KIT, "pod", f), f"{self.K}/{f}")
        self.NTD = f"{self.h}/r8ns/nt"
        self.C = f"{self.h}/r8ns/code"

    def rw(self, src, dst):
        t = open(src, "rb").read().decode("utf-8")
        t = t.replace("/workspace/", self.w + "/").replace("/home/nvidia/", self.h + "/")
        os.makedirs(os.path.dirname(_io(dst)), exist_ok=True)
        with open(_io(dst), "wb") as fh:
            fh.write(t.encode("utf-8"))

    def put(self, path, text="x\n"):
        os.makedirs(os.path.dirname(_io(path)), exist_ok=True)
        with open(_io(path), "wb") as fh:
            fh.write(text.encode("utf-8") if isinstance(text, str) else text)
        return path

    def populate(self, arm="r10scr", step=21837, tree=True, config=True, cfg_md5=True, eq=None, reach="PASS"):
        """Everything pod_r10_nt.sh checks BEFORE the D8 block, then the D8 pieces as asked. eq: None | 'pass' | 'fail' | 'otherTree'."""
        n = self.NTD
        run = f"{n}/runs/nt-{arm}-s0"
        self.put(f"{n}/x4c/pod_a1xc_nt.out", f"chosen={step}\nZZNT_ALL_DONE\n")
        self.put(f"{n}/x2x3/pod_k0.out", "ZZK0POD_DONE\n")
        self.put(f"{run}/summary.json", '{"done": true, "final_step": 24956}\n')
        self.put(f"{run}/zerograd_gate.json", "{}\n")
        self.put(f"{run}/metrics.jsonl", "{}\n")
        self.put(f"{n}/AMENDMENT_ACK_R10READ_{arm.upper()}.txt", "go\n")
        ck = self.put(f"{run}/ckpt_ema_{step}.pt", b"ckpt-bytes")
        md5 = hashlib.md5(b"ckpt-bytes").hexdigest()
        lines = [f"{md5}  {self.w}/r8ns/nt/runs/nt-{arm}-s0/ckpt_ema_{step}.pt"]
        if config:
            self.put(f"{run}/config.json", '{"r10_scorer": {"built": true}}\n')
            if cfg_md5:
                lines.append(f"{hashlib.md5(open(_io(f'{run}/config.json'), 'rb').read()).hexdigest()}  {self.w}/r8ns/nt/runs/nt-{arm}-s0/config.json")
        self.put(f"{self.K}/r10_md5_{arm}.txt", "\n".join(lines) + "\n")
        if tree:
            self.put(f"{self.C}/tree_r10_{arm}_{SCR_COMMIT[:12]}/TREE_COMMIT.txt", f"{SCR_COMMIT} git archive copy; subset: test\n")
        # the shim (first python3) and its verifier
        self.put(f"{self.w}/r8ns/syspy/bin/python3", f"#!/bin/bash\nexec {PY} \"$@\"\n")
        self.put(f"{self.w}/r8ns/syspy/verify.py", "print('VERS 1.26.4 2.1.4 x')\n")
        # the fake $PY: answers only for r10_reach.py (writes the verdict the test asks for); never runs a model
        self.put(f"{self.h}/venvs/tanitad-train/bin/python",
                 '#!/bin/bash\ncase "$1" in *r10_reach.py) out=""; while [ $# -gt 0 ]; do [ "$1" = --out ] && out=$2; shift; done; '
                 f'printf \'{{"verdict": "{reach}"}}\\n\' > "$out";; esac\n')
        if eq:
            tc = SCR_COMMIT if eq != "otherTree" else "0" * 40
            self.put(f"{n}/r10read/{arm}/eq_a1xc/EQ_A1XC.json", json.dumps({"verdict": "PASS" if eq != "fail" else "FAIL", "tree_commit": tc}, indent=1) + "\n")
        return ck

    def run(self, script, *args, env=None, timeout=120):
        e = dict(os.environ, **(env or {}))
        e["PATH"] = f"{self.w}/r8ns/syspy/bin" + os.pathsep + e.get("PATH", "")
        e.pop("R10_EQ_A1XC", None)
        e.update(env or {})
        p = subprocess.run([BASH, f"{self.K}/{script}", *args], capture_output=True, text=True, encoding="utf-8", errors="replace", env=e, timeout=timeout, cwd=_io(self.root))
        return p.returncode, p.stdout + p.stderr


@pytest.fixture
def pod(tmp_path):
    return Pod(tmp_path / "fakepod")


def source_env(pod, arm, eq=False, show="R10TREE TANITAD_REPO R8_LAUNCH_TREE PYTHONPATH R7CODE R6IN ROAD SPEED CFG X23 R10X R10RUN R10_TREE_COMMIT"):
    script = f"export R10_ARM={arm}; " + ("export R10_EQ_A1XC=1; " if eq else "") + f". {pod.K}/r10_env.sh; " + "; ".join(f'echo "{v}=${{{v}}}"' for v in show.split())
    p = subprocess.run([BASH, "-c", script], capture_output=True, text=True, encoding="utf-8", errors="replace", cwd=_io(pod.root))
    return dict(ln.split("=", 1) for ln in p.stdout.splitlines() if "=" in ln), p.stdout + p.stderr


# --------------------------------------------------------------------------------------------------------------------------------------------------------
# 1. r10_env.sh: the arm's tree and config replace x2x3_env.sh's (the failure of 2026-12-10)
# --------------------------------------------------------------------------------------------------------------------------------------------------------
@need_bash
def test_env_r10scr_points_every_tree_name_at_the_arm_tree_and_cfg_at_the_arm_config(pod):
    v, out = source_env(pod, "r10scr")
    T = f"{pod.C}/tree_r10_r10scr_{SCR_COMMIT[:12]}"
    assert v["R10_TREE_COMMIT"] == SCR_COMMIT and v["R10TREE"] == T, out
    assert v["TANITAD_REPO"] == T and v["R8_LAUNCH_TREE"] == T
    assert v["PYTHONPATH"] == f"{T}/stack:{T}/taniteval:{pod.h}/r8ns/overlay_scipy"          # overlay_scipy stays last
    assert v["R7CODE"] == f"{T}/FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-09-28-refcv7-standard-tests/navsim/code"
    assert v["R6IN"] == f"{T}/FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-09-23-refcv6-standard-tests/navsim/raw/inputs"
    assert v["ROAD"] == f"{v['R6IN']}/road_plane_navhard_warmup_logs.json" and v["SPEED"] == f"{v['R6IN']}/speed_limits_navtest.json.gz"
    assert v["CFG"] == f"{pod.NTD}/runs/nt-r10scr-s0/config.json" and v["CFG"] == f"{v['R10RUN']}/config.json"
    assert v["CFG"] != f"{pod.h}/r8ns/ckpt/config.json"                                     # NOT A1's bridge config
    assert "/code/tree/" not in v["PYTHONPATH"] and not v["TANITAD_REPO"].endswith("/code/tree")
    assert v["X23"] == v["R10X"]


@need_bash
@pytest.mark.parametrize("arm", ["r10wps", "r10bev"])
def test_env_unpinned_arms_have_no_commit_and_a_tree_that_cannot_exist(pod, arm):
    v, out = source_env(pod, arm)
    assert v["R10_TREE_COMMIT"] == "" and v["R10TREE"].endswith(f"tree_r10_{arm}_UNPINNED"), out
    assert not os.path.exists(_io(v["R10TREE"])) and v["TANITAD_REPO"] == v["R10TREE"]


@need_bash
def test_env_eq_mode_keeps_the_arm_tree_but_rolls_with_A1s_bridge_config_into_its_own_dir(pod):
    v, out = source_env(pod, "r10scr", eq=True)
    assert v["CFG"] == f"{pod.h}/r8ns/ckpt/config.json", out                                # A1's bridge config
    assert v["R10TREE"].endswith(f"tree_r10_r10scr_{SCR_COMMIT[:12]}") and v["TANITAD_REPO"] == v["R10TREE"]
    assert v["X23"] == f"{v['R10X']}/eq_a1xc" and v["X23"] != v["R10X"]
    off, _ = source_env(pod, "r10scr", eq=False)
    assert off["CFG"] != v["CFG"], "RED: without the control flag the arm's own config must be used"


# --------------------------------------------------------------------------------------------------------------------------------------------------------
# 2. pod_r10_nt.sh refusals (fake pod)
# --------------------------------------------------------------------------------------------------------------------------------------------------------
@need_bash
def test_nt_dry_green_has_no_D8_refusal_and_lists_the_reach_and_eq_gates(pod):
    pod.populate(eq="pass")
    rc, out = pod.run("pod_r10_nt.sh", "r10scr", "21837", "--dry")
    d8 = [m for m in ("no_arm_tree_commit", "arm_tree", "arm_config", "lever_unreachable", "eq_a1xc_not_pass") if f"DRY_WOULD_REFUSE ZZREFUSE_{m}" in out]
    assert not d8, out
    assert "r10_reach.py --arm r10scr" in out and f"--config {pod.NTD}/runs/nt-r10scr-s0/config.json" in out and "--expect-tree" in out
    assert "ZZDRY_END" in out


@need_bash
@pytest.mark.parametrize("kw,marker", [
    (dict(tree=False), "arm_tree"),
    (dict(config=False), "arm_config"),
    (dict(cfg_md5=False), "arm_config"),
    (dict(eq=None), "eq_a1xc_not_pass"),
    (dict(eq="fail"), "eq_a1xc_not_pass"),
    (dict(eq="otherTree"), "eq_a1xc_not_pass"),
])
def test_RED_nt_dry_lists_each_D8_refusal(pod, kw, marker):
    kw = dict(dict(eq="pass"), **kw)
    pod.populate(**kw)
    rc, out = pod.run("pod_r10_nt.sh", "r10scr", "21837", "--dry")
    assert f"DRY_WOULD_REFUSE ZZREFUSE_{marker}" in out, out


@need_bash
def test_RED_nt_dry_wrong_tree_commit_in_TREE_COMMIT_txt_and_unpinned_arms(pod):
    pod.populate(eq="pass")
    pod.put(f"{pod.C}/tree_r10_r10scr_{SCR_COMMIT[:12]}/TREE_COMMIT.txt", "fb47a583 git archive copy\n")
    rc, out = pod.run("pod_r10_nt.sh", "r10scr", "21837", "--dry")
    assert "DRY_WOULD_REFUSE ZZREFUSE_arm_tree" in out, out
    rc, out = pod.run("pod_r10_nt.sh", "r10bev", "21837", "--dry")
    assert "DRY_WOULD_REFUSE ZZREFUSE_no_arm_tree_commit" in out and "DRY_WOULD_REFUSE ZZREFUSE_arm_tree" in out, out


@need_bash
def test_RED_nt_dry_tampered_config_md5(pod):
    pod.populate(eq="pass")
    pod.put(f"{pod.NTD}/runs/nt-r10scr-s0/config.json", '{"r10_scorer": {"built": false}}\n')        # bytes differ from the paired md5
    rc, out = pod.run("pod_r10_nt.sh", "r10scr", "21837", "--dry")
    assert "DRY_WOULD_REFUSE ZZREFUSE_arm_config" in out and "md5 of" in out, out


@need_bash
def test_RED_nt_live_refuses_by_name_and_exits_before_any_roll(tmp_path):
    def fresh(name, **kw):                                                                         # one fake pod per scenario (no state carried over)
        p = Pod(tmp_path / name)
        p.populate(**kw)
        return p.run("pod_r10_nt.sh", "r10scr", "21837")
    rc, out = fresh("a", tree=False, eq="pass")
    assert rc == 10 and "ZZREFUSE_arm_tree" in out and "ZZROLLED" not in out, out
    rc, out = fresh("b", eq="pass", reach="FAIL")                                                  # the reach artifact is a FAIL
    assert rc == 10 and "ZZREFUSE_lever_unreachable" in out and "ZZROLLED" not in out and "ZZREFUSE_eq_a1xc_not_pass" not in out, out
    rc, out = fresh("c", eq=None, reach="PASS")                                                    # reach passes, no EQ verdict
    assert rc == 10 and "ZZREFUSE_eq_a1xc_not_pass" in out and "ZZROLLED" not in out, out
    rc, out = fresh("d", eq="fail", reach="PASS")                                                  # a FAIL verdict is not a PASS
    assert rc == 10 and "ZZREFUSE_eq_a1xc_not_pass" in out, out
    rc, out = fresh("e", config=False, eq="pass")
    assert rc == 10 and "ZZREFUSE_arm_config" in out, out


@need_bash
def test_nt_live_with_every_D8_gate_green_goes_past_them(pod):
    pod.populate(eq="pass")
    rc, out = pod.run("pod_r10_nt.sh", "r10scr", "21837")
    for m in ("arm_tree", "arm_config", "lever_unreachable", "eq_a1xc_not_pass", "no_arm_tree_commit"):
        assert f"ZZREFUSE_{m}" not in out, out
    assert "ZZREFUSE_missing_input" in out, "the next gate after D8 (the kit's input list) is reached"       # the fake pod lacks the NavSim inputs: expected


# --------------------------------------------------------------------------------------------------------------------------------------------------------
# 3. pod_r10_eq.sh (fake pod, dry)
# --------------------------------------------------------------------------------------------------------------------------------------------------------
@need_bash
def test_eq_runner_dry_uses_A1s_config_the_arm_tree_and_an_own_output_dir(pod):
    pod.populate(eq=None)
    a1c = f"{pod.NTD}/x4c/navtest/xc_SMOKE20/bridge_navtest"
    for a in ("R8_LEGAL", "R8_LEGAL_s1"):
        pod.put(f"{a1c}/rows_{a}.jsonl", "{}\n")
    pod.put(f"{pod.K}/../a1xc/a1xc_md5.txt", "d" * 32 + f"  {pod.NTD}/runs/nt-a1x-cont-s0/ckpt_ema_21837.pt\n")
    rc, out = pod.run("pod_r10_eq.sh", "r10scr", "--dry")
    assert "DRY_WOULD_REFUSE ZZREFUSE_eq_config" not in out and "DRY_WOULD_REFUSE ZZREFUSE_arm_tree" not in out, out
    eqd = f"{pod.NTD}/r10read/r10scr/eq_a1xc"
    assert f"{eqd}/navtest/eq_{SCR_COMMIT[:12]}_SMOKE20" in out, out                            # the roll goes to the control's own dir, tagged by the tree commit
    assert f"{pod.NTD}/runs/nt-a1x-cont-s0/ckpt_ema_21837.pt" in out                            # A1X-C's EMA, not the arm's
    assert "eq_a1xc.py --banked-dir" in out and f"--tree-commit {SCR_COMMIT}" in out and f"--out {eqd}/EQ_A1XC.json" in out
    assert "ZZDRY_END" in out


@need_bash
def test_RED_eq_runner_refuses_without_the_arm_tree_and_for_an_unpinned_arm(pod):
    pod.populate(tree=False, eq=None)
    rc, out = pod.run("pod_r10_eq.sh", "r10scr", "--dry")
    assert "DRY_WOULD_REFUSE ZZREFUSE_arm_tree" in out, out
    rc, out = pod.run("pod_r10_eq.sh", "r10wps", "--dry")
    assert "DRY_WOULD_REFUSE ZZREFUSE_no_arm_tree_commit" in out, out
    rc, out = pod.run("pod_r10_eq.sh", "zzz", "--dry")
    assert "ZZREFUSE_bad_arm" in out and rc == 9


# --------------------------------------------------------------------------------------------------------------------------------------------------------
# 4. code/eq_a1xc.py -- the comparator
# --------------------------------------------------------------------------------------------------------------------------------------------------------
def _row(tok, off=0.0, poses=True, knots=True, i=0):
    r = {"token": tok, "stage": 1, "arm": "R8_LEGAL", "source": "refcv8"}
    if knots:
        r["knots"] = [[0.5 * k + i * 0.001 + off, 0.01 * k, 0.0] for k in range(1, 9)]
    if poses:
        r["poses"] = [[1.0 * k + i * 0.002 + off, 0.02 * k, 0.001] for k in range(1, 9)]
    return r


def _write(d, arm, rows):
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, f"rows_{arm}.jsonl"), "w", encoding="utf-8", newline="\n") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")


def _dirs(tmp_path, new_mut=None, banked_mut=None):
    b, n = str(tmp_path / "banked"), str(tmp_path / "new")
    toks = [f"tok{i:02d}" for i in range(20)]
    for arm in ("R8_LEGAL", "R8_LEGAL_s1"):
        _write(b, arm, [_row(t, i=i) for i, t in enumerate(toks)])
        _write(n, arm, [_row(t, i=i) for i, t in enumerate(toks)])
    if new_mut:
        new_mut(n, toks)
    if banked_mut:
        banked_mut(b, toks)
    return b, n


def _cli(b, n, out, *extra):
    return EQ.main(["--banked-dir", b, "--new-dir", n, "--tree-commit", SCR_COMMIT, "--out", out, *extra])


def test_eq_identical_rows_PASS_with_the_full_record(tmp_path, capsys):
    b, n = _dirs(tmp_path)
    out = str(tmp_path / "eq" / "EQ_A1XC.json")
    assert _cli(b, n, out) == 0
    j = json.load(open(out))
    assert j["verdict"] == "PASS" and j["n_tokens"] == 20 and j["tolerance_m"] == 1e-4 and j["tree_commit"] == SCR_COMMIT
    assert set(j["max_abs_m"]) == {"R8_LEGAL", "R8_LEGAL_s1"} and all(v == 0.0 for v in j["max_abs_m"].values())
    for arm in j["md5"]:
        assert len(j["md5"][arm]["banked_rows_md5"]) == 32 and len(j["md5"][arm]["new_rows_md5"]) == 32
    assert re.search(r'"verdict": "PASS"', open(out).read()) and re.search(f'"tree_commit": "{SCR_COMMIT}"', open(out).read())   # what the pod greps


def test_eq_5e5_off_is_inside_the_tolerance_PASS(tmp_path):
    def mut(n, toks):
        rows = [_row(t, off=(5e-5 if t == "tok07" else 0.0), i=i) for i, t in enumerate(toks)]
        _write(n, "R8_LEGAL", rows)
    b, n = _dirs(tmp_path, mut)
    out = str(tmp_path / "o.json")
    assert _cli(b, n, out) == 0 and json.load(open(out))["max_abs_m"]["R8_LEGAL"] == pytest.approx(5e-5, abs=1e-9)


def test_RED_eq_2e4_off_in_one_token_of_one_seed_FAIL_exit3(tmp_path):
    def mut(n, toks):
        _write(n, "R8_LEGAL_s1", [_row(t, off=(2e-4 if t == "tok19" else 0.0), i=i) for i, t in enumerate(toks)])
    b, n = _dirs(tmp_path, mut)
    out = str(tmp_path / "o.json")
    assert _cli(b, n, out) == 3
    j = json.load(open(out))
    assert j["verdict"] == "FAIL" and j["max_abs_m"]["R8_LEGAL_s1"] > 1e-4 and j["max_abs_m"]["R8_LEGAL"] == 0.0


def test_RED_eq_a_difference_in_knots_only_or_poses_only_is_caught(tmp_path):
    for field in ("knots", "poses"):
        def mut(n, toks, field=field):
            rows = [_row(t, i=i) for i, t in enumerate(toks)]
            rows[3][field][2][0] += 3e-4
            _write(n, "R8_LEGAL", rows)
        d = tmp_path / field
        d.mkdir()
        b, n = _dirs(d, mut)
        assert _cli(b, n, str(d / "o.json")) == 3, field


def test_RED_eq_token_set_mismatch_refuses_exit2_and_writes_nothing(tmp_path, capsys):
    def mut(n, toks):
        _write(n, "R8_LEGAL", [_row(t if t != "tok05" else "tokXX", i=i) for i, t in enumerate(toks)])
    b, n = _dirs(tmp_path, mut)
    out = str(tmp_path / "o.json")
    assert _cli(b, n, out) == 2 and not os.path.exists(out) and "token sets differ" in capsys.readouterr().out


@pytest.mark.parametrize("which", ["poses", "knots"])
def test_RED_eq_missing_plan_field_refuses_exit2(tmp_path, capsys, which):
    def mut(n, toks):
        rows = [_row(t, i=i) for i, t in enumerate(toks)]
        del rows[0][which]
        _write(n, "R8_LEGAL", rows)
    b, n = _dirs(tmp_path, mut)
    out = str(tmp_path / "o.json")
    assert _cli(b, n, out) == 2 and not os.path.exists(out) and f"no plan field '{which}'" in capsys.readouterr().out


def test_RED_eq_wrong_count_duplicate_token_missing_file_and_nan_refuse(tmp_path):
    def few(n, toks):
        _write(n, "R8_LEGAL", [_row(t, i=i) for i, t in enumerate(toks[:19])])
    def few_b(b, toks):
        _write(b, "R8_LEGAL", [_row(t, i=i) for i, t in enumerate(toks[:19])])
    d = tmp_path / "a"; d.mkdir()
    b, n = _dirs(d, few, few_b)
    assert _cli(b, n, str(d / "o.json")) == 2                                   # 19 tokens on both sides: not the 20 the ruling names
    d = tmp_path / "b"; d.mkdir()
    b, n = _dirs(d, lambda n, toks: _write(n, "R8_LEGAL", [_row("tok00") for _ in range(20)]))
    assert _cli(b, n, str(d / "o.json")) == 2                                   # duplicate token
    d = tmp_path / "c"; d.mkdir()
    b, n = _dirs(d)
    os.remove(os.path.join(n, "rows_R8_LEGAL_s1.jsonl"))
    assert _cli(b, n, str(d / "o.json")) == 2                                   # one seed's file missing
    d = tmp_path / "e"; d.mkdir()
    def nan(n, toks):
        rows = [_row(t, i=i) for i, t in enumerate(toks)]
        rows[1]["poses"][0][0] = float("nan")
        _write(n, "R8_LEGAL", rows)
    b, n = _dirs(d, nan)
    assert _cli(b, n, str(d / "o.json")) == 2                                   # NaN is not 'equal within tolerance'


# --------------------------------------------------------------------------------------------------------------------------------------------------------
# 5. code/r10_reach.py -- the reachability check (real refcv10_scorer + the real model sources of the export; a stand-in torch model)
# --------------------------------------------------------------------------------------------------------------------------------------------------------
torch = pytest.importorskip("torch")
nn = torch.nn
needs_stack = pytest.mark.skipif(not (EXP and os.path.isfile(os.path.join(EXP, "stack", "tanitad", "refs", "refcv10_scorer.py"))), reason="export stack not found (R10_EXPORT)")


def _scorer():
    p = os.path.join(EXP, "stack")
    if p not in sys.path:
        sys.path.insert(0, p)
    from tanitad.refs import refcv10_scorer
    return refcv10_scorer


class _Dec(nn.Module):
    def __init__(self):
        super().__init__()
        self.r8_cfg = object()
        self.d = 16
        self.lin = nn.Linear(16, 16)


class _Core(nn.Module):
    def __init__(self):
        super().__init__()
        self.decoder = _Dec()


class _Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.core = _Core()


class _Args:
    def __init__(self, on):
        self.online_pdm_scorer, self.r10_scorer_hidden, self.w_r10_scorer, self.seed = on, 32, 1.0, 0


def _built(on):
    sc = _scorer()
    m = _Model()
    cfg = sc.attach(m, _Args(on))
    m.eval()
    stamp = sc.declared_stamp(m, _Args(on)) if cfg.enabled else None
    return m, ({"r10_scorer": stamp} if stamp else {}), sc


def _srcs():
    r = os.path.join(EXP, "stack", "tanitad", "refs")
    return open(os.path.join(r, "refc_v3.py"), encoding="utf-8").read(), open(os.path.join(r, "refc.py"), encoding="utf-8").read()


def _checks(m, cfg, sc, tree=None, **kw):
    ms, ds = _srcs()
    kw.setdefault("model_src", ms)
    kw.setdefault("dec_src", ds)
    kw.setdefault("tanitad_file", os.path.join(EXP, "stack", "tanitad", "__init__.py"))
    return RR.evaluate("r10scr", m, cfg, tree or EXP, scorer=sc, **kw)


def _by(checks):
    return {c["name"]: c["ok"] for c in checks}


@needs_stack
def test_reach_GREEN_a_model_with_the_heads_and_the_selector_wired_passes_every_check():
    m, cfg, sc = _built(True)
    cs = _checks(m, cfg, sc)
    assert RR.verdict_of(cs) == "PASS", cs
    assert set(_by(cs)) >= {"tree_is_arm_tree", "config_declares", "heads_built", "eval_mode", "decoder_emits", "selector_wired", "selector_reads_heads"}


@needs_stack
def test_RED_reach_with_A1s_config_the_heads_are_not_built_and_the_check_FAILS():
    m, cfg, sc = _built(False)                                  # A1's bridge config: --online-pdm-scorer absent -> attach builds nothing
    cs = _checks(m, cfg, sc)
    b = _by(cs)
    assert RR.verdict_of(cs) == "FAIL" and not b["heads_built"] and not b["config_declares"], cs


@needs_stack
def test_RED_reach_each_mutation_turns_exactly_its_check_red():
    m, cfg, sc = _built(True)
    ms, ds = _srcs()
    # delete the single call that makes the heads the eval rank key
    ms_mut = re.sub(r"[^\n]*_r10s\.selection_override\([^\n]*\n", "", ms)
    assert ms_mut != ms and not _by(_checks(m, cfg, sc, model_src=ms_mut))["selector_wired"]
    # the decoder never exports the logits
    ds_mut = re.sub(r"[^\n]*out\['r10_term_logits'\] = _r10_logits[^\n]*\n", "", ds)
    assert ds_mut != ds and not _by(_checks(m, cfg, sc, dec_src=ds_mut))["decoder_emits"]
    # train mode: the pick would be the training rank
    m.train()
    assert not _by(_checks(m, cfg, sc))["eval_mode"]
    m.eval()

    class IdentityScorer:                                       # a selection_override that ignores the heads
        selection_score = staticmethod(sc.selection_score)

        @staticmethod
        def selection_override(out, blended, training):
            return blended
    assert not _by(_checks(m, cfg, IdentityScorer))["selector_reads_heads"]
    # a tree other than the arm's
    assert not _by(_checks(m, cfg, sc, tree="C:/some/other/tree"))["tree_is_arm_tree"]
    # the heads exist but the state_dict carries none of their keys is impossible by construction; an unbuilt decoder is covered by the A1 test above


@needs_stack
def test_reach_an_arm_with_no_defined_check_FAILS_and_the_cli_records_a_failed_build(tmp_path):
    assert RR.verdict_of(RR.evaluate("r10wps", object(), {}, "x")) == "FAIL"
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "refcv8_bridge.py").write_text("def load_refcv8(ckpt, config, device='cpu', precision='auto'):\n"
                                          "    raise SystemExit('Unexpected key(s) in state_dict: core.decoder.r10_scr.mlp.0.weight')\n", encoding="utf-8")
    cfgp = tmp_path / "config.json"
    cfgp.write_text("{}", encoding="utf-8")
    out = tmp_path / "r10_reach.json"
    rc = RR.main(["--arm", "r10scr", "--pkg-code", str(pkg), "--ckpt", "x.pt", "--config", str(cfgp), "--expect-tree", "T", "--out", str(out)])
    j = json.loads(out.read_text())
    assert rc == 3 and j["verdict"] == "FAIL" and j["checks"][0]["name"] == "model_build" and "r10_scr" in j["checks"][0]["detail"]
    assert re.search(r'"verdict": "FAIL"', out.read_text()) and not re.search(r'"verdict": *"PASS"', out.read_text())


# --------------------------------------------------------------------------------------------------------------------------------------------------------
# 6. tree install + lists + generator + static pins
# --------------------------------------------------------------------------------------------------------------------------------------------------------
def test_tree_install_script_has_every_refusal_and_never_deletes_or_overwrites():
    t = open(os.path.join(KIT, "pod", "r10_tree_install.sh"), encoding="utf-8").read()
    for z in ("ZZREFUSE_bad_arm", "ZZREFUSE_no_arm_tree_commit", "ZZREFUSE_commit_not_pinned", "ZZREFUSE_target_exists", "ZZREFUSE_no_blob_list", "ZZREFUSE_stage_missing",
              "ZZREFUSE_tree_missing", "ZZREFUSE_tree_blob", "ZZREFUSE_tree_not_verified", "ZZREFUSE_tree_extra_files", "ZZR10TREE_OK", "TREE_COMMIT.txt"):
        assert z in t, z
    assert not re.search(r"\brm\b|rmtree|rsync --delete", t), "the installer must not delete anything"
    assert t.index("ZZREFUSE_target_exists") < t.index("mkdir -p \"$TMP\"") and t.index("mv \"$TMP\" \"$TARGET\"") > t.index("ZZREFUSE_tree_not_verified")


@pytest.mark.skipif(not shutil.which("git") or not BASH, reason="git / bash not found")
def test_the_installers_blob_formula_equals_git_hash_object(tmp_path):
    f = tmp_path / "f.bin"
    f.write_bytes(b"line one\r\nline two\n\x00\xff")
    got = subprocess.run([BASH, "-c", f"{{ printf 'blob %s\\0' \"$(stat -c %s '{f.as_posix()}')\"; cat '{f.as_posix()}'; }} | sha1sum | cut -c1-40"], capture_output=True, text=True).stdout.strip()
    want = subprocess.run(["git", "hash-object", "--no-filters", str(f)], capture_output=True, text=True).stdout.strip()
    assert got == want and len(got) == 40


def test_tree_lists_match_each_other_and_the_subset_rules():
    files = open(os.path.join(KIT, "thor", "r10scr_tree_files.txt"), encoding="utf-8").read().splitlines()
    blobs = [ln.split(" ", 1) for ln in open(os.path.join(KIT, "thor", "r10scr_tree_blobs.tsv"), encoding="utf-8").read().splitlines()]
    assert len(files) == 2213 and len(blobs) == 2380 and len(set(files)) == len(files)
    assert all(re.fullmatch(r"[0-9a-f]{40}", s) for s, _ in blobs) and len({p for _, p in blobs}) == len(blobs)
    assert all(f.startswith(("stack/", "taniteval/")) for f in files)
    assert not [f for f in files if f.startswith(("stack/experiments/", "taniteval/results/"))]
    assert set(files) <= {p for _, p in blobs}
    fw = [p for _, p in blobs if p.startswith("FlyWheels/")]
    assert len(fw) == 167 and all(p.startswith("FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-09-") for p in fw)
    # what the read imports from the arm's tree must be in the list
    for must in ("stack/tanitad/refs/refcv10_scorer.py", "stack/tanitad/eval/refcv7_loader.py", "stack/tanitad/refs/refc_v3.py"):
        assert must in files, must
    assert any(p.endswith("2026-09-28-refcv7-standard-tests/navsim/code/gpu_lock.py") for p in fw)
    assert any(p.endswith("2026-09-23-refcv6-standard-tests/navsim/raw/inputs/speed_limits_navtest.json.gz") for p in fw)


def test_tree_items_tsv_is_one_L_group_for_the_pinned_commit():
    ln = open(os.path.join(KIT, "thor", "r10scr_tree_items.tsv"), encoding="utf-8").read().splitlines()
    assert len(ln) == 1
    g, mode, src, dst, lst = ln[0].split("\t")
    assert (g, mode) == ("R10SCRT", "L") and src.endswith(f"launch_tree_r10scr_{SCR_COMMIT[:12]}") and dst.endswith(f"r10scr_{SCR_COMMIT[:12]}") and lst.endswith("r10scr_tree_files.txt")
    assert src.startswith("/home/nvidia/r8ns/nt/") and dst.startswith("/workspace/r8ns/nt/r10tree_stage/")


def test_D8_is_appended_verbatim_and_pins_only_r10scr():
    t = open(os.path.join(KIT, "MM_RULINGS_R10READ.md"), encoding="utf-8").read()
    assert "## D8 (MM 2026-12-10, pre-data: no R10 arm has been rolled or scored)" in t
    for s in ("Pinned launch commits: R10-SCR\n> `3ef9b2a93ecbc6a1161a55871390ab32ad2e0f0e`; R10-WPS and R10-BEV: none yet (their reads refuse until pinned).",
              "equal within 1e-4 m max abs**", "Both outcomes are committed here, before any data."):
        assert s in t, s
    env = open(os.path.join(KIT, "pod", "r10_env.sh"), encoding="utf-8").read()
    assert env.count(SCR_COMMIT) == 1 and re.search(r"r10scr\) R10_TREE_COMMIT=" + SCR_COMMIT, env) and '*) R10_TREE_COMMIT=""' in env


@pytest.mark.parametrize("f", ["pod/pod_r10_eq.sh", "pod/r10_tree_install.sh", "dev/r10_tree_lists.sh", "code/r10_reach.py", "code/eq_a1xc.py", "thor/r10scr_tree_files.txt", "thor/r10scr_tree_blobs.tsv", "thor/r10scr_tree_items.tsv"])
def test_new_files_are_LF_only_and_scripts_parse(f):
    raw = open(os.path.join(KIT, f), "rb").read()
    assert b"\r" not in raw
    if f.endswith(".sh") and BASH:
        assert subprocess.run([BASH, "-n", os.path.join(KIT, f)], capture_output=True).returncode == 0


@pytest.mark.skipif(not INC or not os.path.isdir(os.path.join(INC, "2026-12-06-a1xc-read")), reason="A1X-C kit not found (R10_EXPORT)")
def test_generator_check_prints_nothing_and_exits_0():
    p = subprocess.run([sys.executable, os.path.join(KIT, "code", "build_r10_scripts.py"), "--a1xc-dir", os.path.join(INC, "2026-12-06-a1xc-read"), "--out", KIT, "--check"],
                       capture_output=True, text=True)
    assert p.returncode == 0 and p.stdout == "" and p.stderr == "", (p.stdout, p.stderr)
