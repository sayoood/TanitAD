"""thor/thor_prep.sh (the steps the pod kit left to MM actions): pin, tree install, battery dir, md5 pairing -- on a tiny synthetic tree, with a RED arm for every refusal."""
import hashlib
import os
import subprocess
import tarfile

import pytest

from conftest import BASH, HERE, THOR

COMMIT = "a" * 40
FILES = {"stack/tanitad/__init__.py": b"x = 1\n", "stack/ops/ov.json": b'{"k": "/p"}\n', "FlyWheels/one/code/f.py": b"y = 2\n"}


def blob(b):
    return hashlib.sha1(b"blob %d\0" % len(b) + b).hexdigest()


def msys(p):
    """Git-bash tar reads `C:/x` as host `C`: hand the scripts MSYS paths (`/c/x`)."""
    s = str(p).replace("\\", "/")
    return "/" + s[0].lower() + s[2:] if len(s) > 2 and s[1] == ":" else s


def sh(sb, funcs, env=None, dry=0, job="r10bev"):
    kit = sb / "kit"
    e = dict(os.environ)
    e.update({"COMMIT": COMMIT, "SB": msys(sb), "KITD": msys(kit), "PREP": os.path.join(THOR, "thor_prep.sh").replace("\\", "/"), "FUNCS": funcs, "DRY": str(dry), "THOR_JOB": job})
    e.update(env or {})
    drv = sb / "drv.sh"
    drv.write_text(open(os.path.join(HERE, "test_thor_prep.sh.tmpl"), encoding="utf-8").read(), encoding="utf-8", newline="\n")
    return subprocess.run([BASH, str(drv).replace("\\", "/")], capture_output=True, text=True, encoding="utf-8", env=e)


def make(sb, tamper=None, extra=False, wrong_sha=False, no_tar=False, runenv_commit=COMMIT):
    (sb / "kit" / "trees").mkdir(parents=True)
    (sb / "kit" / "blobs").mkdir()
    src = sb / "src"
    for rel, data in FILES.items():
        p = src / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data if rel != tamper else data + b"#")
    if extra:
        (src / "stack" / "extra.py").write_text("z\n", encoding="utf-8")
    (sb / "kit" / "blobs" / "r10bev_tree_blobs.tsv").write_text("".join(f"{blob(d)} {r}\n" for r, d in FILES.items()), encoding="utf-8", newline="\n")
    tp = sb / "kit" / "trees" / f"r10bev_{COMMIT[:12]}.tar.gz"
    if not no_tar:
        with tarfile.open(tp, "w:gz") as t:
            t.add(src / "stack", arcname="stack")
            t.add(src / "FlyWheels", arcname="FlyWheels")
        sha = hashlib.sha256(tp.read_bytes()).hexdigest()
        (sb / "kit" / "trees" / (tp.name + ".sha256")).write_text(("0" * 64 if wrong_sha else sha) + "  " + tp.name + "\n", encoding="utf-8", newline="\n")
    (sb / "run.env").write_text(f"export COMMIT={runenv_commit}\nPYTHON=x\n", encoding="utf-8", newline="\n")
    (sb / "batt").mkdir()
    (sb / "batt" / "r8_repoint.py").write_text("r = 1\n", encoding="utf-8", newline="\n")
    (sb / "batt" / "refcv8_eval_remap_devbox.json").write_text("{}\n", encoding="utf-8", newline="\n")
    (sb / "run").mkdir()


def test_pin_green_and_red(tmp_path):
    make(tmp_path)
    assert "ZZREFUSE" not in sh(tmp_path, "tp_pin").stdout
    make(tmp_path / "b", runenv_commit="b" * 40)
    r = sh(tmp_path / "b", "tp_pin")
    assert "ZZREFUSE_arm_tree_pin" in r.stdout and r.returncode == 10


def test_tree_installs_verified_and_is_idempotent(tmp_path):
    make(tmp_path)
    r = sh(tmp_path, "tp_tree")
    assert "ZZTHORTREE_OK r10bev" in r.stdout and "files=3" in r.stdout, r.stdout + r.stderr
    t = tmp_path / f"tree_r10_r10bev_{COMMIT[:12]}"
    assert (t / "TREE_COMMIT.txt").read_text(encoding="utf-8").split()[0] == COMMIT and (t / "stack" / "ops" / "ov.json").read_bytes() == FILES["stack/ops/ov.json"]
    again = sh(tmp_path, "tp_tree")
    assert "already installed" in again.stdout and "ZZREFUSE" not in again.stdout


@pytest.mark.parametrize("kw,marker", [({"tamper": "stack/tanitad/__init__.py"}, "ZZREFUSE_tree_blob"), ({"extra": True}, "ZZREFUSE_tree_extra_files"), ({"wrong_sha": True}, "ZZREFUSE_tree_tar_sha"), ({"no_tar": True}, "ZZREFUSE_no_tree_tar")])
def test_RED_tree_refusals_install_nothing(tmp_path, kw, marker):
    make(tmp_path, **kw)
    r = sh(tmp_path, "tp_tree")
    assert marker in r.stdout, r.stdout
    assert not (tmp_path / f"tree_r10_r10bev_{COMMIT[:12]}").exists()


def test_RED_an_existing_tree_of_another_commit_is_never_overwritten(tmp_path):
    make(tmp_path)
    t = tmp_path / f"tree_r10_r10bev_{COMMIT[:12]}"
    t.mkdir()
    (t / "TREE_COMMIT.txt").write_text("b" * 40 + " other\n", encoding="utf-8")
    r = sh(tmp_path, "tp_tree")
    assert "ZZREFUSE_arm_tree" in r.stdout and (t / "TREE_COMMIT.txt").read_text(encoding="utf-8").startswith("b")


def test_dry_plans_and_writes_nothing(tmp_path):
    make(tmp_path)
    r = sh(tmp_path, "tp_tree; tp_batt; echo PLANNED=$TP_PLANNED", dry=1)
    assert "DRY_PREP tree" in r.stdout and "DRY_PREP batt" in r.stdout and "PLANNED=1" in r.stdout
    assert not (tmp_path / f"tree_r10_r10bev_{COMMIT[:12]}").exists() and not (tmp_path / "batt_r10").exists()


def test_batt_copies_base_with_the_override_and_refuses_overwrite(tmp_path):
    make(tmp_path)
    assert "ZZTHORTREE_OK" in sh(tmp_path, "tp_tree").stdout
    r = sh(tmp_path, "tp_batt")
    assert "ZZTHORBATT_OK" in r.stdout, r.stdout
    b = tmp_path / "batt_r10"
    assert (b / "refcv8_eval_remap_devbox.json").read_bytes() == FILES["stack/ops/ov.json"] and (b / "r8_repoint.py").read_text(encoding="utf-8") == "r = 1\n" and (b / "BATT_ORIGIN.txt").exists()
    assert "already installed" in sh(tmp_path, "tp_batt").stdout
    (b / "refcv8_eval_remap_devbox.json").write_text("{}\n", encoding="utf-8")
    (b / "BATT_ORIGIN.txt").unlink()
    assert "ZZREFUSE_arm_batt" in sh(tmp_path, "tp_batt").stdout


def test_md5_pairs_with_the_banked_value_and_refuses_a_mismatch(tmp_path):
    make(tmp_path)
    ck = tmp_path / "run" / "ckpt_ema_21837.pt"
    ck.write_bytes(b"weights")
    m = hashlib.md5(b"weights").hexdigest()
    (tmp_path / "run" / "config.json").write_text("{}\n", encoding="utf-8")
    ok = sh(tmp_path, "tp_md5; echo GOT=$THOR_CKPT_MD5", env={"A1XC_CKPT_MD5": m}, job="a1xc")
    assert f"ZZTHORMD5_OK a1xc ckpt_md5={m}" in ok.stdout and f"GOT={m}" in ok.stdout
    bad = sh(tmp_path, "tp_md5", env={"A1XC_CKPT_MD5": "0" * 32}, job="a1xc")
    assert "ZZREFUSE_md5_pair" in bad.stdout and bad.returncode == 10
    (tmp_path / "run" / "STOPPED.json").write_text('{"md5": {"ckpt_ema_21837.pt": "' + m + '"}}\n', encoding="utf-8")
    assert f"ZZTHORMD5_OK r10wps ckpt_md5={m}" in sh(tmp_path, "tp_md5", job="r10wps").stdout
    (tmp_path / "run" / "STOPPED.json").write_text('{"md5": {"ckpt_ema_21837.pt": "' + "1" * 32 + '"}}\n', encoding="utf-8")
    assert "ZZREFUSE_md5_pair" in sh(tmp_path, "tp_md5", job="r10wps").stdout
    bev = sh(tmp_path, "tp_md5", job="r10bev")
    assert "none-RECORDED-ONLY" in bev.stdout        # R10-BEV has no banked md5: recorded, never invented
