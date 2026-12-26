"""Tests for thor/r10s3_wp10_chain.sh (fake builders, fake run dir, fake /proc; Git bash, no Python in the chain, no network).
Run whole file, one process:  C:/Users/Admin/venvs/tanitad/Scripts/python.exe -m pytest -q -p no:cacheprovider --basetemp=C:/Users/Admin/wp10prep/bt_<n> <this file>
"""
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

import pytest

BASH = r"C:\Program Files\Git\bin\bash.exe"
KIT = Path(__file__).resolve().parents[1]
CHAIN = KIT / "thor" / "r10s3_wp10_chain.sh"

FAKE_STR = r'''#!/bin/bash
# fake build_r10_str_labels.py: args --token-table --logs-dir --out --now-row --workers --allow-failures [--limit]
while [ $# -gt 0 ]; do case "$1" in --out) OUT=$2;; --limit) LIM=$2;; --now-row) NOW=$2;; esac; shift; done
echo "store limit=${LIM:-all} now=$NOW" > "$OUT"
printf '{"n_ok": 90, "n_failed": 0, "n_masked": 10, "masked_by_short_log": 2}\n' > "$OUT.build.json"
echo '{"n_ok": 90}'
'''
FAKE_HIER = r'''#!/bin/bash
while [ $# -gt 0 ]; do case "$1" in --out) OUT=$2;; --aux) AUX=$2;; --v9-md5) M=$2;; --lat-variant) LV=$2;; esac; shift; done
echo "table aux=$(basename $AUX) v9=$M lat=$LV" > "$OUT"; md5sum "$OUT" | cut -c1-32 > "$OUT.md5"
'''
FAKE_PY = '#!/bin/bash\nscript=$1; shift; exec bash "$script" "$@"\n'


def blob(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def put(p: Path, text: str, mode_x=False):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(text.encode())
    return p


class Rig:
    def __init__(self, root: Path):
        self.root = root
        self.tree = root / "tools"
        files = {"stack/scripts/build_r10_str_labels.py": FAKE_STR, "stack/scripts/build_r10_hier_const.py": FAKE_HIER, "stack/tanitad/__init__.py": "# x\n"}
        lines = []
        for rel, txt in files.items():
            put(self.tree / rel, txt)
            lines.append(f"{blob(txt.encode())} {rel}")
        put(self.tree / "TREE_COMMIT.txt", "a" * 40 + " fake\n")
        put(root / "blobs.tsv", "\n".join(lines) + "\n")
        put(root / "py.sh", FAKE_PY)
        self.logs = root / "logs"; self.logs.mkdir()
        put(root / "tt.json", json.dumps({"rows": [{"clip_id": str(i), "token": f"t{i}", "log_name": "l"} for i in range(100)]}))
        put(root / "v9.npz", "v9bytes"); put(root / "v9.manifest.json", "{}"); put(root / "s2.jsonl.gz", "s2"); put(root / "aux.npz", "aux")
        self.v9md5 = hashlib.md5(b"v9bytes").hexdigest()
        self.run = root / "wps"; self.run.mkdir()
        self.proc = root / "proc"; self.proc.mkdir()
        self.out = root / "labels" / "r10_s3"; (root / "labels").mkdir()

    def env(self, **kw):
        e = dict(os.environ)
        e.update(TOOLS_TREE=self.tree.as_posix(), BLOBS=(self.root / "blobs.tsv").as_posix(), OUT_DIR=self.out.as_posix(), STR_PYTHON=(self.root / "py.sh").as_posix(),
                 HIER_PYTHON=(self.root / "py.sh").as_posix(), WITH_HIER="1", AUX_NPZ=(self.root / "aux.npz").as_posix(), V9_MD5=self.v9md5,
                 LOGS_DIR=self.logs.as_posix(), TOKEN_TABLE=(self.root / "tt.json").as_posix(), V9_NPZ=(self.root / "v9.npz").as_posix(),
                 S2_LABELS=(self.root / "s2.jsonl.gz").as_posix(), WPS_RUN=self.run.as_posix(), PROC_ROOT=self.proc.as_posix(), WAIT_SEC="1", WAIT_MAX_SEC="60",
                 MIN_FREE_GB="0", TIMING_LIMIT="10", WORKERS="2")
        e.update(kw)
        return e

    def finish_wps(self, zerograd=True):
        s = {"done": True, "arm": "r10wps"}
        if zerograd:
            s["zerograd_gate"] = {"status": "PASS"}
        (self.run / "summary.json").write_text(json.dumps(s))

    def start_trainer(self, pid="4242"):
        d = self.proc / pid; d.mkdir(exist_ok=True)
        (d / "cmdline").write_bytes(b"/venv/bin/python\0/x/stack/scripts/refc_v3_train.py\0--arm\0hier\0")

    def stop_trainer(self, pid="4242"):
        (self.proc / pid / "cmdline").unlink(); (self.proc / pid).rmdir()

    def run_chain(self, mode, chain=CHAIN, timeout=60, **kw):
        return subprocess.run([BASH, str(chain), mode], env=self.env(**kw), capture_output=True, text=True, encoding="utf-8", timeout=timeout)

    def popen(self, mode, chain=CHAIN, **kw):
        return subprocess.Popen([BASH, str(chain), mode], env=self.env(**kw), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8")


@pytest.fixture
def rig(tmp_path):
    return Rig(tmp_path)


def outputs(r):  # anything the chain built or wrote into the out dir
    return sorted(p.name for p in r.out.glob("*")) if r.out.exists() else []


def test_dry_prints_every_command_and_builds_nothing(rig):
    p = rig.run_chain("DRY")
    assert p.returncode == 0, p.stdout + p.stderr
    for needle in ("DRY_CMD timing", "DRY_CMD str", "DRY_CMD hier", "--now-row 9", "--lat-variant a", "--limit 10", "--v9-md5 " + rig.v9md5, "ZZWP10-DRY-END", "nice -n 10"):
        assert needle in p.stdout, needle
    assert not rig.out.exists()                      # nothing built, nothing created
    assert "ZZWP10-DONE" not in p.stdout


def test_dry_without_hier_needs_no_aux_and_prints_no_hier_command(rig):
    p = rig.run_chain("DRY", WITH_HIER="0", AUX_NPZ="", HIER_PYTHON="", V9_MD5="")
    assert p.returncode == 0 and "DRY_CMD hier" not in p.stdout and "DRY_CMD str" in p.stdout, p.stdout


@pytest.mark.parametrize("var", ["TOOLS_TREE", "BLOBS", "OUT_DIR", "STR_PYTHON", "WITH_HIER", "AUX_NPZ", "V9_MD5", "HIER_PYTHON"])
def test_required_variables_have_no_default(rig, var):
    p = rig.run_chain("DRY", **{var: ""})
    assert p.returncode == 9 and f"ZZWP10-REFUSE_missing_var_{var}" in p.stdout, p.stdout


def test_bad_mode_refused(rig):
    assert "ZZWP10-REFUSE_bad_mode" in rig.run_chain("BUILD").stdout


def test_refuses_tampered_tools_file(rig):
    (rig.tree / "stack/scripts/build_r10_hier_const.py").write_bytes(b"#!/bin/bash\necho tampered\n")
    p = rig.run_chain("DRY")
    assert p.returncode == 11 and "ZZWP10-REFUSE_tools_blob stack/scripts/build_r10_hier_const.py" in p.stdout and "ZZWP10-REFUSE_tools_not_verified" in p.stdout


def test_refuses_extra_and_missing_tools_files(rig):
    put(rig.tree / "stack/tanitad/extra.py", "x")
    assert "ZZWP10-REFUSE_tools_extra_files" in rig.run_chain("DRY").stdout
    (rig.tree / "stack/tanitad/extra.py").unlink(); (rig.tree / "stack/tanitad/__init__.py").unlink()
    assert "ZZWP10-REFUSE_tools_missing stack/tanitad/__init__.py" in rig.run_chain("DRY").stdout


def test_pycache_is_tolerated(rig):
    put(rig.tree / "stack/tanitad/__pycache__/x.cpython-310.pyc", "bc")
    assert rig.run_chain("DRY").returncode == 0


def test_refuses_missing_input_and_existing_output(rig):
    (rig.root / "v9.manifest.json").unlink()
    assert "ZZWP10-REFUSE_input_missing" in rig.run_chain("DRY").stdout
    put(rig.root / "v9.manifest.json", "{}")
    rig.out.mkdir(); (rig.out / "r10_str_navtrain_v1.zip").write_text("old")
    p = rig.run_chain("DRY")
    assert "ZZWP10-REFUSE_output_exists" in p.stdout and (rig.out / "r10_str_navtrain_v1.zip").read_text() == "old"


def test_refuses_wrong_v9_md5_missing_aux_and_low_disk(rig):
    assert "ZZWP10-REFUSE_v9_md5" in rig.run_chain("DRY", V9_MD5="0" * 32).stdout
    assert "ZZWP10-REFUSE_input_missing" in rig.run_chain("DRY", AUX_NPZ=(rig.root / "nope.npz").as_posix()).stdout
    assert "ZZWP10-REFUSE_low_disk" in rig.run_chain("DRY", MIN_FREE_GB="99999999").stdout


def test_run_refuses_on_existing_output_without_overwriting(rig):
    rig.finish_wps(); rig.out.mkdir(); (rig.out / "r10_hier_const.json").write_text("old")
    p = rig.run_chain("RUN")
    assert "ZZWP10-REFUSE_output_exists" in p.stdout and (rig.out / "r10_hier_const.json").read_text() == "old" and not (rig.out / "r10_str_navtrain_v1.zip").exists()


def test_run_full_chain_records_and_installs(rig):
    rig.finish_wps()
    p = rig.run_chain("RUN")
    assert p.returncode == 0, p.stdout
    names = outputs(rig)
    assert names == ["r10_hier_const.json", "r10_hier_const.json.md5", "r10_str_navtrain_v1.zip", "r10_str_navtrain_v1.zip.build.json", "wp10_chain.status", "wp10_record.json"], names
    rec = json.loads((rig.out / "wp10_record.json").read_text())
    smd5 = hashlib.md5((rig.out / "r10_str_navtrain_v1.zip").read_bytes()).hexdigest()
    cmd5 = hashlib.md5((rig.out / "r10_hier_const.json").read_bytes()).hexdigest()
    assert rec["outputs"]["launch_values"] == {"_R10S3_STR_LABELS_MD5": smd5, "_R10S3_HIER_CONST_MD5": cmd5}
    assert rec["tools_commit"] == "a" * 40 and rec["inputs"]["v9_release"]["md5"] == rig.v9md5 and rec["inputs"]["aux"]["bytes"] == 3
    assert rec["str_build"]["n_ok"] == 90 and rec["str_build"]["n_masked"] == 10 and rec["timing"]["rows"] == 10
    assert "--limit 10" in rec["argv"]["timing"] and "--limit" not in rec["argv"]["str"] and "--now-row 9" in rec["argv"]["str"]
    assert "lat=a" in (rig.out / "r10_hier_const.json").read_text() and "limit=all" in (rig.out / "r10_str_navtrain_v1.zip").read_text()
    st = (rig.out / "wp10_chain.status").read_text()
    assert st.rstrip().endswith(f"ZZWP10-DONE str_md5={smd5} const_md5={cmd5} record={rig.out.as_posix()}/wp10_record.json")
    assert not list(rig.out.glob(".wp10_work.*"))        # the chain's own scratch is gone
    low = st.lower()
    assert "fail" not in low and "error" not in low       # a watcher must not match a progress line


def test_run_strategic_only(rig):
    rig.finish_wps()
    p = rig.run_chain("RUN", WITH_HIER="0", AUX_NPZ="", HIER_PYTHON="", V9_MD5="")
    assert p.returncode == 0 and "const_md5=none" in p.stdout and not (rig.out / "r10_hier_const.json").exists()


def _scenario_waits(rig, chain):
    """True iff the chain builds NOTHING while (a) summary.json is done:true WITHOUT a zerograd_gate record, and (b) a trainer process runs; and proceeds once both clear."""
    (rig.run / "summary.json").write_text('{"done": true, "arm": "r10wps"}')       # the trainer's own marker: no zerograd record
    proc = rig.popen("RUN", chain=chain)
    try:
        time.sleep(4)
        waited_zg = proc.poll() is None and not any(n.startswith("r10_") for n in outputs(rig))
        rig.finish_wps(); rig.start_trainer()
        time.sleep(4)
        waited_tr = proc.poll() is None and not any(n.startswith("r10_") for n in outputs(rig))
        rig.stop_trainer()
        out, _ = proc.communicate(timeout=60)
        proceeded = proc.returncode == 0 and "ZZWP10-DONE" in out and (rig.out / "r10_hier_const.json").exists()
        return waited_zg, waited_tr, proceeded
    finally:
        if proc.poll() is None:
            proc.kill(); proc.communicate()


def test_run_waits_for_zerograd_record_and_for_trainer_exit(rig):
    assert _scenario_waits(rig, CHAIN) == (True, True, True)


def test_wait_times_out_with_a_named_refusal(rig):
    p = rig.run_chain("RUN", WAIT_MAX_SEC="2")                # no summary.json at all
    assert p.returncode == 12 and "ZZWP10-REFUSE_wait_timeout" in p.stdout and not any(n.startswith("r10_") for n in outputs(rig))


def test_trainer_match_ignores_other_processes(rig):
    rig.finish_wps()
    d = rig.proc / "77"; d.mkdir(); (d / "cmdline").write_bytes(b"/usr/bin/vim\0notes_refc_v3.txt\0")
    assert rig.run_chain("RUN").returncode == 0


def _mutant(tmp: Path, old: str, new: str) -> Path:
    src = CHAIN.read_text(encoding="utf-8")
    assert src.count(old) == 1, old
    m = tmp / "mutant_chain.sh"
    m.write_bytes(src.replace(old, new).encode("utf-8"))
    return m


def test_RED_wait_that_ignores_the_zerograd_record_is_caught(rig, tmp_path):
    m = _mutant(tmp_path, "&& grep -q '\"zerograd_gate\"' \"$m\" 2>/dev/null", "")
    assert _scenario_waits(rig, m) != (True, True, True)       # the mutant builds while the record is absent -> the scenario detects it
    assert _scenario_waits.__name__                            # (control: the unmutated chain passes in the test above)


def test_RED_wait_that_ignores_the_trainer_process_is_caught(rig, tmp_path):
    m = _mutant(tmp_path, "elif pid=$(trainer_running); then", "elif false; then")
    res = _scenario_waits(rig, m)
    assert res[1] is False, res
