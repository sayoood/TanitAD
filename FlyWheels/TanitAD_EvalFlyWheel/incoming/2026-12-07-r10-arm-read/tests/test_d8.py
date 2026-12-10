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
        for f in ("r10_env.sh", "pod_common_r10.sh", "pod_r10_nt.sh", "pod_r10_eq.sh", "r10_batt_install.sh"):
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

    def populate(self, arm="r10scr", step=21837, tree=True, config=True, cfg_md5=True, eq=None, reach="PASS", batt="ok", ovfile="ok"):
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
        if tree:
            self.populate_override(arm, lines, batt=batt, ovfile=ovfile)
            self.put(f"{self.K}/r10_md5_{arm}.txt", "\n".join(lines) + "\n")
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

    def populate_override(self, arm, lines, batt="ok", ovfile="ok"):
        """D8(e): the tree's recorded override (names 2 label files), the base battery dir, the per-arm battery dir and the md5 lines of the named files.
        batt: ok | none | json_differs | repoint_differs. ovfile: ok | missing | md5_bad | no_md5_line."""
        T = f"{self.C}/tree_r10_{arm}_{SCR_COMMIT[:12]}"
        names = [f"{self.h}/r8ns/nt/labels/a1/f_agents.jsonl.xz", f"{self.h}/r8ns/nt/labels/a1/f_agents_3d.jsonl.xz"]
        ov = json.dumps({"--agent-join": names[0], "--join3d": names[1]}, indent=1) + "\n"
        self.put(f"{T}/stack/ops/refcv8nt_eval_remap_thor.json", ov)
        for i, n in enumerate(names):
            if ovfile == "missing" and i == 1:
                continue
            self.put(n, f"label-bytes-{i}\n")
            md5 = hashlib.md5(f"label-bytes-{i}\n".encode()).hexdigest()
            if ovfile == "md5_bad" and i == 0:
                md5 = "0" * 32
            if ovfile == "no_md5_line" and i == 0:
                continue
            lines.append(f"{md5}  {n}")
        base = f"{self.C}/batt"
        self.put(f"{base}/r8_repoint.py", "# repoint\n")
        self.put(f"{base}/refcv8_eval_remap_devbox.json", "{}\n")
        self.put(f"{base}/other.py", "x = 1\n")
        if batt != "none":
            b = f"{self.C}/batt_r10_{arm}_{SCR_COMMIT[:12]}"
            self.put(f"{b}/r8_repoint.py", "# repoint\n" if batt != "repoint_differs" else "# repoint HACKED\n")
            self.put(f"{b}/refcv8_eval_remap_devbox.json", ov if batt != "json_differs" else "{}\n")
            self.put(f"{b}/other.py", "x = 1\n")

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


def source_env(pod, arm, eq=False, show="R10TREE TANITAD_REPO R8_LAUNCH_TREE PYTHONPATH R7CODE R6IN ROAD SPEED CFG X23 R10X R10RUN R10_TREE_COMMIT", inherit=None):
    script = f"export R10_ARM={arm}; " + ("export R10_EQ_A1XC=1; " if eq else "") + f". {pod.K}/r10_env.sh; " + "; ".join(f'echo "{v}=${{{v}}}"' for v in show.split())
    e = dict(os.environ, **(inherit or {}))
    p = subprocess.run([BASH, "-c", script], capture_output=True, text=True, encoding="utf-8", errors="replace", cwd=_io(pod.root), env=e)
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
        d.mkdir(parents=True)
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


@pytest.mark.parametrize("f", ["pod/pod_r10_eq.sh", "pod/r10_tree_install.sh", "pod/r10_batt_install.sh", "pod/r10_env.sh", "pod/pod_r10_nt.sh", "dev/mk_r10_md5.sh", "dev/r10_tree_lists.sh", "code/r10_reach.py", "code/eq_a1xc.py", "thor/r10scr_tree_files.txt", "thor/r10scr_tree_blobs.tsv", "thor/r10scr_tree_items.tsv"])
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


# --------------------------------------------------------------------------------------------------------------------------------------------------------
# 7. MM RULING D8(e) (2026-12-10): the arm's recorded eval override reaches the build through a PER-ARM battery dir; the files it names are md5-paired
# --------------------------------------------------------------------------------------------------------------------------------------------------------
ENV_SHOW = "R8_BATTERY_CODE R10_BATT R10_BATT_BASE R10_OVERRIDE_REL REFCV6_REMAP_OVERRIDES REFCV7_REMAP_OVERRIDES REFCV6_KIT REFCV7_KIT REFCV6_REPO REFCV7_REPO R10TREE"
STALE = {"REFCV6_REMAP_OVERRIDES": "/stale/a.json", "REFCV7_REMAP_OVERRIDES": "/stale/b.json", "REFCV6_KIT": "/stale", "REFCV7_KIT": "/stale", "REFCV6_REPO": "/stale", "REFCV7_REPO": "/stale"}


@need_bash
def test_env_arm_branch_points_R8_BATTERY_CODE_at_the_per_arm_dir_and_unsets_inherited_REFCV_env(pod):
    v, out = source_env(pod, "r10scr", show=ENV_SHOW, inherit=dict(STALE, R8_BATTERY_CODE=f"{pod.C}/batt"))
    b = f"{pod.C}/batt_r10_r10scr_{SCR_COMMIT[:12]}"
    assert v["R8_BATTERY_CODE"] == b and v["R10_BATT"] == b and v["R10_BATT_BASE"] == f"{pod.C}/batt", out
    assert v["R10_OVERRIDE_REL"] == "stack/ops/refcv8nt_eval_remap_thor.json"
    for k in STALE:
        assert v[k] == "", (k, out)                                    # r8_repoint.configure_env() sets them; an inherited one must not survive


@need_bash
def test_RED_env_eq_mode_never_points_at_the_arm_batt_even_with_it_inherited_and_unsets_the_env(pod):
    b = f"{pod.C}/batt_r10_r10scr_{SCR_COMMIT[:12]}"
    v, out = source_env(pod, "r10scr", eq=True, show=ENV_SHOW, inherit=dict(STALE, R8_BATTERY_CODE=b))
    assert v["R8_BATTERY_CODE"] == f"{pod.C}/batt" != b, out
    assert all(v[k] == "" for k in STALE), out
    off, _ = source_env(pod, "r10scr", eq=False, show=ENV_SHOW, inherit=dict(R8_BATTERY_CODE=f"{pod.C}/batt"))
    assert off["R8_BATTERY_CODE"] == b, "RED: without the control flag the arm's battery dir must be used even when the caller exported the default"


@need_bash
@pytest.mark.parametrize("arm", ["r10wps", "r10bev"])
def test_env_unpinned_arms_have_no_override_and_a_batt_that_cannot_exist(pod, arm):
    v, out = source_env(pod, arm, show=ENV_SHOW)
    assert v["R10_OVERRIDE_REL"] == "" and v["R10_BATT"].endswith(f"batt_r10_{arm}_UNPINNED") and not os.path.exists(_io(v["R10_BATT"])), out


@need_bash
def test_nt_dry_green_has_no_D8e_refusal_and_lists_the_checks(pod):
    pod.populate(eq="pass")
    rc, out = pod.run("pod_r10_nt.sh", "r10scr", "21837", "--dry")
    assert not [m for m in ("arm_batt", "arm_eval_override_file", "arm_eval_override_md5") if f"DRY_WOULD_REFUSE ZZREFUSE_{m}" in out], out
    assert "DRY_CHECK D8(e): arm_batt" in out and "arm_eval_override_file" in out and "arm_eval_override_md5" in out and "ZZDRY_END would_refuse=" in out, out


@need_bash
@pytest.mark.parametrize("kw,marker,frag", [
    (dict(batt="none"), "arm_batt", "missing"),                                  # no per-arm battery dir
    (dict(batt="json_differs"), "arm_batt", "not byte-equal"),                   # its json is not the arm's recorded override
    (dict(batt="repoint_differs"), "arm_batt", "r8_repoint.py"),                 # r8_repoint.py is not the pod's
    (dict(ovfile="missing"), "arm_eval_override_file", "f_agents_3d.jsonl.xz"),  # a file the override names is absent
    (dict(ovfile="md5_bad"), "arm_eval_override_md5", "f_agents.jsonl.xz"),      # its md5 differs from the paired list
    (dict(ovfile="no_md5_line"), "arm_eval_override_md5", "f_agents.jsonl.xz"),  # no md5 line at all
])
def test_RED_nt_D8e_each_refusal_by_name_dry_and_live(tmp_path, kw, marker, frag):
    kw = dict(dict(eq="pass"), **kw)
    p = Pod(tmp_path / "dry")
    p.populate(**kw)
    rc, out = p.run("pod_r10_nt.sh", "r10scr", "21837", "--dry")
    assert f"DRY_WOULD_REFUSE ZZREFUSE_{marker}" in out and frag in out, out
    q = Pod(tmp_path / "live")
    q.populate(**kw)
    rc, out = q.run("pod_r10_nt.sh", "r10scr", "21837")
    assert rc == 10 and f"ZZREFUSE_{marker}" in out and frag in out and "ZZROLLED" not in out and "ZZREFUSE_lever_unreachable" not in out, out


@need_bash
def test_RED_nt_D8e_override_unset_for_an_arm_with_none_refuses_arm_batt(pod):
    pod.populate(eq="pass")
    rc, out = pod.run("pod_r10_nt.sh", "r10bev", "21837", "--dry")
    assert "DRY_WOULD_REFUSE ZZREFUSE_arm_batt" in out and "R10_OVERRIDE_REL=''" in out, out


@need_bash
def test_RED_nt_D8e_an_inherited_R8_BATTERY_CODE_cannot_slip_in(pod):
    pod.populate(eq="pass")
    rc, out = pod.run("pod_r10_nt.sh", "r10scr", "21837", "--dry", env={"R8_BATTERY_CODE": f"{pod.C}/batt"})
    assert "DRY_WOULD_REFUSE ZZREFUSE_arm_batt" not in out, "the script's own env sourcing sets R8_BATTERY_CODE for the arm read, whatever the caller exported"


@need_bash
def test_nt_live_with_every_D8e_gate_green_goes_past_them(pod):
    pod.populate(eq="pass")
    rc, out = pod.run("pod_r10_nt.sh", "r10scr", "21837")
    for m in ("arm_batt", "arm_eval_override_file", "arm_eval_override_md5", "lever_unreachable", "eq_a1xc_not_pass"):
        assert f"ZZREFUSE_{m}" not in out, out
    assert "ZZREFUSE_missing_input" in out, out


# ---- pod/r10_batt_install.sh in the fake pod -------------------------------------------------------------------------------------------------------------
def _tree_and_base(pod, **kw):
    pod.populate(eq="pass", batt="none", **kw)
    return f"{pod.C}/batt_r10_r10scr_{SCR_COMMIT[:12]}"


@need_bash
def test_batt_install_builds_verifies_and_renames_into_place(pod):
    tgt = _tree_and_base(pod)
    rc, out = pod.run("r10_batt_install.sh", "r10scr", "--dry")
    assert rc == 0 and "ZZR10BATT_DRY_END" in out and not os.path.exists(_io(tgt)), out
    rc, out = pod.run("r10_batt_install.sh", "r10scr")
    assert rc == 0 and f"ZZR10BATT_OK r10scr {SCR_COMMIT}" in out, out
    ov = open(_io(f"{pod.C}/tree_r10_r10scr_{SCR_COMMIT[:12]}/stack/ops/refcv8nt_eval_remap_thor.json"), "rb").read()
    assert open(_io(f"{tgt}/refcv8_eval_remap_devbox.json"), "rb").read() == ov
    assert open(_io(f"{tgt}/r8_repoint.py"), "rb").read() == open(_io(f"{pod.C}/batt/r8_repoint.py"), "rb").read() and os.path.exists(_io(f"{tgt}/other.py"))
    o = open(_io(f"{tgt}/BATT_ORIGIN.txt"), encoding="utf-8").read()
    assert f"source_dir {pod.C}/batt" in o and "r8_repoint_sha256 " + hashlib.sha256(b"# repoint\n").hexdigest() in o and SCR_COMMIT in o and "stack/ops/refcv8nt_eval_remap_thor.json" in o
    assert open(_io(f"{pod.C}/batt/refcv8_eval_remap_devbox.json")).read() == "{}\n", "the base battery dir is never touched"
    rc, out = pod.run("r10_batt_install.sh", "r10scr")
    assert rc == 10 and "ZZREFUSE_target_exists" in out, out                       # never overwritten
    assert not [x for x in os.listdir(_io(pod.C)) if ".tmp." in x]
    rc, out = pod.run("pod_r10_nt.sh", "r10scr", "21837", "--dry")                 # the installed dir satisfies the gate
    assert "DRY_WOULD_REFUSE ZZREFUSE_arm_batt" not in out, out


@need_bash
def test_RED_batt_install_refuses_by_name(tmp_path):
    p = Pod(tmp_path / "a")
    _tree_and_base(p)
    os.remove(_io(f"{p.C}/tree_r10_r10scr_{SCR_COMMIT[:12]}/stack/ops/refcv8nt_eval_remap_thor.json"))
    rc, out = p.run("r10_batt_install.sh", "r10scr")
    assert rc == 10 and "ZZREFUSE_no_override_file" in out, out
    p = Pod(tmp_path / "b")
    _tree_and_base(p)
    p.put(f"{p.C}/tree_r10_r10scr_{SCR_COMMIT[:12]}/TREE_COMMIT.txt", "fb47a583 x\n")
    rc, out = p.run("r10_batt_install.sh", "r10scr")
    assert rc == 10 and "ZZREFUSE_arm_tree" in out, out
    p = Pod(tmp_path / "c")
    _tree_and_base(p)
    os.remove(_io(f"{p.C}/batt/r8_repoint.py"))
    rc, out = p.run("r10_batt_install.sh", "r10scr")
    assert rc == 10 and "ZZREFUSE_batt_base" in out, out
    rc, out = p.run("r10_batt_install.sh", "r10wps")
    assert rc == 9 and "ZZREFUSE_no_arm_tree_commit" in out, out
    rc, out = p.run("r10_batt_install.sh", "zzz")
    assert rc == 9 and "ZZREFUSE_bad_arm" in out


def test_batt_install_script_never_deletes_or_overwrites_and_has_every_refusal():
    t = open(os.path.join(KIT, "pod", "r10_batt_install.sh"), encoding="utf-8").read()
    for z in ("ZZREFUSE_bad_arm", "ZZREFUSE_no_arm_tree_commit", "ZZREFUSE_arm_tree", "ZZREFUSE_no_override_file", "ZZREFUSE_batt_base", "ZZREFUSE_target_exists", "ZZREFUSE_batt_verify", "ZZR10BATT_OK", "BATT_ORIGIN.txt"):
        assert z in t, z
    assert not re.search(r"\brm\b|rmtree|rsync --delete", t)
    assert t.index("ZZREFUSE_target_exists") < t.index('mkdir -p "$TMP"') and t.index('mv "$TMP" "$TARGET"') > t.index("ZZREFUSE_batt_verify build failed")


# ---- dev/mk_r10_md5.sh pairs the override's named files (fake ssh / pod.sh; the override json is read from the mirror with `git show`) --------------------------
MIRROR = "C:/Users/Admin/tanitad-push"
OV_REAL = {"/home/nvidia/r8ns/nt/labels/a1/nt_train_plus_eval139_extrinsics.json", "/home/nvidia/r8ns/nt/labels/a1/clip_clock_nt.jsonl", "/home/nvidia/r8ns/nt/labels/a1/nt_train_plus_eval139_vis1_sidecar.npz",
           "/home/nvidia/data/refcv8/nav_compliance_tau_train4572.json", "/home/nvidia/r8ns/nt/labels/a1/nt_train_plus_eval139_agents.jsonl.xz", "/home/nvidia/r8ns/nt/labels/a1/nt_train_plus_eval139_agents_3d.jsonl.xz"}


def _mirror_has_pin():
    try:
        return subprocess.run(["git", "-C", MIRROR, "cat-file", "-e", f"{SCR_COMMIT}:stack/ops/refcv8nt_eval_remap_thor.json"], capture_output=True).returncode == 0
    except Exception:
        return False


def _fake_ssh_env(tmp_path, pod_md5_for=None, missing=None):
    """fake `ssh` (Thor) and fake pod.sh: md5 of a path string is its md5(path); `pod_md5_for` makes ONE path differ on the pod, `missing` makes it absent there."""
    d = tmp_path / "fake"
    d.mkdir(parents=True)
    ck, cfg = "c" * 32, "d" * 32
    thor_txt = f"{ck} /workspace/r8ns/nt/runs/nt-r10scr-s0/ckpt_ema_21837.pt THOR\\n"
    pod_txt = f"{ck} /workspace/r8ns/nt/runs/nt-r10scr-s0/ckpt_ema_21837.pt POD\\n"
    fake = (f'#!/bin/bash\nc="${{@: -1}}"\nbad="{pod_md5_for or ""}"; miss="{missing or ""}"; side=$1\n'
            'case "$c" in\n'
            f'  *md5_thor.txt) printf "{thor_txt}";;\n  *md5_pod.txt) printf "{pod_txt}";;\n  *items.tsv) echo "ok";;\n'
            f'  "md5sum /home/nvidia/r8ns/nt/runs/nt-r10scr-s0/config.json") echo "{cfg}  x";;\n'
            f'  "md5sum /workspace/r8ns/nt/runs/nt-r10scr-s0/config.json") echo "{cfg}  x";;\n'
            '  md5sum*) p=${c#md5sum }; p=${p//\\\'/}; '
            'if [ "$side" = POD ] && [ "$p" = "$miss" ]; then exit 1; fi; '
            'h=$(printf "%s" "$p" | md5sum | cut -c1-32); if [ "$side" = POD ] && [ "$p" = "$bad" ]; then h=$(printf "%s" "bad" | md5sum | cut -c1-32); fi; echo "$h  $p";;\n'
            'esac\n')
    # the same script serves as ssh (called as `ssh -n -o ... host cmd`; side = THOR) and as pod.sh (`bash pod.sh cmd`; side = POD)
    (d / "ssh").write_text(fake.replace('side=$1', 'side=THOR'), encoding="utf-8", newline="\n")
    (d / "pod.sh").write_text(fake.replace('side=$1', 'side=POD'), encoding="utf-8", newline="\n")
    return d


def _run_mk(tmp_path, d):
    env = dict(os.environ, SSH_BIN=str(d / "ssh").replace("\\", "/"), THOR_SSH="fake-thor-never-resolves", POD_SH=str(d / "pod.sh").replace("\\", "/"), MIRROR=MIRROR, PYX=PY)
    p = subprocess.run([BASH, os.path.join(KIT, "dev", "mk_r10_md5.sh"), "r10scr", "21837"], capture_output=True, text=True, encoding="utf-8", errors="replace", env=env, timeout=120)
    return p.returncode, p.stdout + p.stderr


@need_bash
@pytest.mark.skipif(not _mirror_has_pin(), reason="the mirror C:/Users/Admin/tanitad-push does not carry the pinned launch commit")
def test_mk_md5_pairs_every_override_file_and_refuses_a_mismatch_or_a_missing_file(tmp_path):
    rc, out = _run_mk(tmp_path, _fake_ssh_env(tmp_path / "g"))
    assert rc == 0 and "ZZR10MD5_OK" in out, out
    lines = [ln for ln in out.splitlines() if re.match(r"^[0-9a-f]{32}  ", ln)]
    assert {ln.split("  ", 1)[1] for ln in lines} >= OV_REAL and any("ckpt_ema_21837.pt" in ln for ln in lines) and any(ln.endswith("/config.json") for ln in lines), out   # old lines kept, override files added
    bad = "/home/nvidia/r8ns/nt/labels/a1/clip_clock_nt.jsonl"
    rc, out = _run_mk(tmp_path, _fake_ssh_env(tmp_path / "h", pod_md5_for=bad))
    assert rc == 10 and f"ZZREFUSE_override_md5_pair {bad}" in out, out
    rc, out = _run_mk(tmp_path, _fake_ssh_env(tmp_path / "i", missing=bad))
    assert rc == 10 and f"ZZREFUSE_override_file_missing {bad}" in out, out


def test_mk_md5_static_pins():
    t = open(os.path.join(KIT, "dev", "mk_r10_md5.sh"), encoding="utf-8").read()
    for s in ("ZZREFUSE_override_md5_pair", "ZZREFUSE_override_file_missing", "ZZREFUSE_no_arm_tree_commit", "refcv8nt_eval_remap_thor.json", "git -C", "ZZREFUSE_cfg_md5_pair", "ZZREFUSE_md5_pair"):
        assert s in t, s
    assert t.index("ZZREFUSE_override_md5_pair") < t.index("--write ]")


# ---- code/r10_reach.py: eval_override_used -------------------------------------------------------------------------------------------------------------
BATT = "/home/nvidia/r8ns/code/batt_r10_r10scr_3ef9b2a93ecb"


def _remap(src="recorded override", flags=("--agent-join", "--join3d"), ovf=f"{BATT}/refcv8_eval_remap_devbox.json"):
    return {"remapped": {f: {"thor": "t", "local": "l", "source": src} for f in flags}, "overrides_file": ovf}


def test_override_check_green_and_each_red():
    assert RR.check_override(_remap(), BATT)["ok"]
    assert not RR.check_override(_remap(src="kit default"), BATT)["ok"]                          # the failure of 2026-12-10: the kit's default file in place of the override
    assert not RR.check_override(_remap(flags=("--agent-join",)), BATT)["ok"]                     # --join3d not remapped at all
    assert not RR.check_override(_remap(ovf="/home/nvidia/r8ns/code/batt/refcv8_eval_remap_devbox.json"), BATT)["ok"]   # the default battery dir's json
    assert not RR.check_override(_remap(ovf=None), BATT)["ok"] and not RR.check_override(None, BATT)["ok"] and not RR.check_override(_remap(), None)["ok"]


def test_override_check_compares_resolved_paths(monkeypatch):
    """MEASURED 2026-12-10 on the pod: the loader recorded overrides_file as /workspace/r8ns/code/<batt>/... (r8_repoint resolves __file__) while
    R8_BATTERY_CODE named /home/nvidia/r8ns/code/<batt> (a symlink to the same dir), and an abspath comparison failed the correct file.
    The fake realpath stands in for that symlink; with abspath in _norm the first assert goes RED."""
    def fake_realpath(p, *a, **k):
        s = str(p).replace("\\", "/")
        return "/workspace/r8ns/" + s[len("/home/nvidia/r8ns/"):] if s.startswith("/home/nvidia/r8ns/") else s
    monkeypatch.setattr(RR.os.path, "realpath", fake_realpath)
    assert RR.check_override(_remap(ovf="/workspace/r8ns/code/batt_r10_r10scr_3ef9b2a93ecb/refcv8_eval_remap_devbox.json"), BATT)["ok"]
    assert not RR.check_override(_remap(ovf="/workspace/r8ns/code/batt/refcv8_eval_remap_devbox.json"), BATT)["ok"]   # the default dir still fails


@needs_stack
def test_reach_override_check_is_added_only_when_the_loader_record_is_passed():
    m, cfg, sc = _built(True)
    assert "eval_override_used" not in _by(_checks(m, cfg, sc))
    cs = _checks(m, cfg, sc, argv_remap=_remap(), battery_code=BATT)
    assert RR.verdict_of(cs) == "PASS" and _by(cs)["eval_override_used"], cs
    cs = _checks(m, cfg, sc, argv_remap=_remap(src="kit default"), battery_code=BATT)
    assert RR.verdict_of(cs) == "FAIL" and not _by(cs)["eval_override_used"]


@needs_stack
def test_reach_cli_records_env_and_the_remap_record_and_gates_on_it(tmp_path, monkeypatch):
    """A stand-in bridge whose load_refcv8 returns the real stand-in model + a rec carrying argv_remap; the CLI records the env and the record, or says plainly it is not reachable."""
    import types
    m, cfg, sc = _built(True)
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "refcv8_bridge.py").write_text("import _stub\ndef load_refcv8(ckpt, config, device='cpu', precision='auto'):\n    return _stub.MODEL, {}, None, _stub.REC, {}\n", encoding="utf-8")
    cfgp = tmp_path / "config.json"
    cfgp.write_text(json.dumps(cfg), encoding="utf-8")
    monkeypatch.setenv("R8_BATTERY_CODE", BATT)
    monkeypatch.setenv("REFCV7_REMAP_OVERRIDES", f"{BATT}/refcv8_eval_remap_devbox.json")
    stub = types.ModuleType("_stub")
    stub.MODEL = m
    monkeypatch.setitem(sys.modules, "_stub", stub)
    monkeypatch.delitem(sys.modules, "refcv8_bridge", raising=False)          # an earlier test imported a failing stand-in under this name
    for rec_in, reachable in ((dict(argv_remap=_remap()), True), (dict(), False)):
        stub.REC = rec_in
        sys.modules.pop("refcv8_bridge", None)
        out = tmp_path / f"r{int(reachable)}.json"
        RR.main(["--arm", "r10scr", "--pkg-code", str(pkg), "--ckpt", "x.pt", "--config", str(cfgp), "--expect-tree", "T", "--out", str(out)])
        j = json.loads(out.read_text())
        assert "eval_override_reachable" in j, j.get("traceback_tail")
        assert j["eval_override_reachable"] is reachable and j["env_before_build"]["R8_BATTERY_CODE"] == BATT and j["env_after_build"]["REFCV7_REMAP_OVERRIDES"].endswith("refcv8_eval_remap_devbox.json")
        names = [c["name"] for c in j["checks"]]
        assert ("eval_override_used" in names) is reachable, names
        if reachable:
            assert j["argv_remap"]["overrides_file"].endswith("refcv8_eval_remap_devbox.json")
    sys.modules.pop("refcv8_bridge", None)


# ---- docs ----------------------------------------------------------------------------------------------------------------------------------------------------
D8E_HEAD = "**D8(e) (MM 2026-12-10, pre-data: R10-SCR's read refused at the reach check before any roll).**"
D8E_TAIL = "MEASURED by hand before any roll: with such a dir the reach check reads PASS on all seven checks."


def test_D8e_is_appended_verbatim_after_D8():
    t = open(os.path.join(KIT, "MM_RULINGS_R10READ.md"), encoding="utf-8").read()
    assert t.count(D8E_HEAD) == 1 and D8E_TAIL in t and t.index(D8E_HEAD) > t.index("## D8 (MM 2026-12-10")
    body = t[t.index(D8E_HEAD):]
    for s in ("`stack/ops/refcv8nt_eval_remap_thor.json` at the launch commit", "`G-EVAL.json` records it as `overrides_file`", "forces `REFCV7_REMAP_OVERRIDES` to `<R8_BATTERY_CODE>/refcv8_eval_remap_devbox.json`",
              "`/home/nvidia/r8ns/code/batt_r10_<arm>_<c12>`", "md5-paired with Thor, or the read refuses by name", "keeps the default `code/batt`, as A1X-C's banked read did"):
        assert s in body, s
    rb = open(os.path.join(KIT, "RUNBOOK.md"), encoding="utf-8").read()
    for s in ("r10_batt_install.sh", "R10SCRL", "arm_batt", "arm_eval_override_file", "arm_eval_override_md5"):
        assert s in rb, s
