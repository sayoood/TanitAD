"""Tests for thor/r10s3_hier_aux_chain.sh (fake builders, fake WP10 status, fake /proc; Git bash, no Python in the chain, no network).
Run whole file, one process:  C:/Users/Admin/venvs/tanitad/Scripts/python.exe -m pytest -q -p no:cacheprovider --basetemp=C:/Users/Admin/wp16/bt_<n> <this file>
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
CHAIN = KIT / "thor" / "r10s3_hier_aux_chain.sh"

FAKE_AUX = r'''#!/bin/bash
# fake build_r10_hier_aux.py: args --out --v9-release --v9-md5 --v2-cache --clip-clock-sidecar --window --max-horizon --window-starts [--limit]
while [ $# -gt 0 ]; do case "$1" in --out) OUT=$2;; --limit) LIM=$2;; --v9-md5) M=$2;; --window-starts) WS=$2;; esac; shift; done
[ -n "${FAKE_AUX_FAIL:-}" ] && exit 3
echo "aux limit=${LIM:-all} v9=$M ws=$WS" > "$OUT"; md5sum "$OUT" | cut -c1-32 > "$OUT.md5"; echo '{"meta": {}}' > "$OUT.provenance.json"
echo "[r10-hier-aux] $OUT md5 x release_rows 5 windows 5${LIM:+ PARTIAL(limit)}"
'''
FAKE_HIER = r'''#!/bin/bash
while [ $# -gt 0 ]; do case "$1" in --out) OUT=$2;; --aux) AUX=$2;; --v9-md5) M=$2;; --lat-variant) LV=$2;; esac; shift; done
[ -s "$AUX" ] || exit 4
echo "table aux=$(basename $AUX) auxmd5=$(md5sum $AUX | cut -c1-32) v9=$M lat=$LV" > "$OUT"; md5sum "$OUT" | cut -c1-32 > "$OUT.md5"
'''
FAKE_PY = '#!/bin/bash\nscript=$1; shift; exec bash "$script" "$@"\n'


def blob(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def put(p: Path, text: str):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(text.encode())
    return p


class Rig:
    def __init__(self, root: Path):
        self.root = root
        self.tree = root / "tools"
        files = {"stack/scripts/build_r10_hier_aux.py": FAKE_AUX, "stack/scripts/build_r10_hier_const.py": FAKE_HIER, "stack/tanitad/__init__.py": "# x\n"}
        lines = []
        for rel, txt in files.items():
            put(self.tree / rel, txt)
            lines.append(f"{blob(txt.encode())} {rel}")
        put(self.tree / "TREE_COMMIT.txt", "b" * 40 + " fake\n")
        put(root / "blobs.tsv", "\n".join(lines) + "\n")
        put(root / "py.sh", FAKE_PY)
        put(root / "v9.npz", "v9bytes"); put(root / "v9.manifest.json", "{}"); put(root / "clock.jsonl", "c")
        self.v9md5 = hashlib.md5(b"v9bytes").hexdigest()
        self.v2 = root / "v2ep"; self.v2.mkdir()
        for i in range(20):
            put(self.v2 / f"clip{i}.v2ep.pt", "x")
        put(self.v2 / "_v2manifest.pt", "m")
        self.proc = root / "proc"; self.proc.mkdir()
        self.out = root / "labels" / "r10_s3"; self.out.parent.mkdir()
        self.wp10 = self.out / "wp10_chain.status"

    def env(self, **kw):
        e = dict(os.environ)
        e.update(TOOLS_TREE=self.tree.as_posix(), BLOBS=(self.root / "blobs.tsv").as_posix(), OUT_DIR=self.out.as_posix(), PYTHON=(self.root / "py.sh").as_posix(),
                 V9_MD5=self.v9md5, V9_NPZ=(self.root / "v9.npz").as_posix(), V2_CACHE=self.v2.as_posix(), CLIP_CLOCK=(self.root / "clock.jsonl").as_posix(),
                 PROC_ROOT=self.proc.as_posix(), WAIT_SEC="1", WAIT_MAX_SEC="60", MIN_FREE_GB="0", TIMING_LIMIT="5")
        e.update(kw)
        return e

    def wp10_done(self):
        self.out.mkdir(parents=True, exist_ok=True)
        self.wp10.write_text("2026-12-11T00:00:00Z r10s3_wp10_chain mode=RUN\n2026-12-11T01:00:00Z ZZWP10-DONE str_md5=a const_md5=none record=x\n")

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


def outputs(r):
    return sorted(p.name for p in r.out.glob("*")) if r.out.exists() else []


def test_dry_prints_every_command_and_builds_nothing(rig):
    p = rig.run_chain("DRY")
    assert p.returncode == 0, p.stdout + p.stderr
    for needle in ("DRY_CMD timing", "DRY_CMD aux", "DRY_CMD hier", "--limit 5", "--v9-md5 " + rig.v9md5, "--lat-variant a", "--window-starts first", "--clip-clock-sidecar",
                   "ZZHIERAUX-DRY-END", "nice -n 10", "DRY_NOW wp10_done=no"):
        assert needle in p.stdout, needle
    assert not rig.out.exists() and "ZZHIERAUX-DONE" not in p.stdout


@pytest.mark.parametrize("var", ["TOOLS_TREE", "BLOBS", "OUT_DIR", "PYTHON", "V9_MD5"])
def test_required_variables_have_no_default(rig, var):
    p = rig.run_chain("DRY", **{var: ""})
    assert p.returncode == 9 and f"ZZHIERAUX-REFUSE_missing_var_{var}" in p.stdout, p.stdout


def test_bad_mode_refused(rig):
    assert "ZZHIERAUX-REFUSE_bad_mode" in rig.run_chain("BUILD").stdout


def test_refuses_tampered_missing_and_extra_tools_files(rig):
    put(rig.tree / "stack/tanitad/extra.py", "x")
    assert "ZZHIERAUX-REFUSE_tools_extra_files" in rig.run_chain("DRY").stdout
    (rig.tree / "stack/tanitad/extra.py").unlink()
    (rig.tree / "stack/scripts/build_r10_hier_aux.py").write_bytes(b"#!/bin/bash\necho tampered\n")
    p = rig.run_chain("DRY")
    assert p.returncode == 11 and "ZZHIERAUX-REFUSE_tools_blob stack/scripts/build_r10_hier_aux.py" in p.stdout
    (rig.tree / "stack/tanitad/__init__.py").unlink()
    assert "ZZHIERAUX-REFUSE_tools_missing stack/tanitad/__init__.py" in rig.run_chain("DRY").stdout


def test_refuses_missing_input_wrong_md5_low_disk_and_a_missing_v2_manifest(rig):
    assert "ZZHIERAUX-REFUSE_v9_md5" in rig.run_chain("DRY", V9_MD5="0" * 32).stdout
    assert "ZZHIERAUX-REFUSE_low_disk" in rig.run_chain("DRY", MIN_FREE_GB="99999999").stdout
    (rig.root / "clock.jsonl").unlink()
    assert "ZZHIERAUX-REFUSE_input_missing" in rig.run_chain("DRY").stdout
    put(rig.root / "clock.jsonl", "c")
    (rig.v2 / "_v2manifest.pt").unlink()
    assert "ZZHIERAUX-REFUSE_manifest_missing" in rig.run_chain("DRY").stdout            # never writes a sidecar into the corpus dir unasked
    assert rig.run_chain("DRY", ALLOW_MANIFEST_BUILD="1").returncode == 0


def test_run_refuses_on_existing_output_without_overwriting(rig):
    rig.wp10_done(); (rig.out / "r10_hier_const.json").write_text("old")
    p = rig.run_chain("RUN")
    assert "ZZHIERAUX-REFUSE_output_exists" in p.stdout and (rig.out / "r10_hier_const.json").read_text() == "old" and not (rig.out / "r10_hier_aux.npz").exists()


def test_run_full_chain_records_and_installs(rig):
    rig.wp10_done()
    p = rig.run_chain("RUN")
    assert p.returncode == 0, p.stdout
    names = outputs(rig)
    assert names == ["hier_aux_chain.status", "hier_aux_record.json", "r10_hier_aux.npz", "r10_hier_aux.npz.md5", "r10_hier_aux.npz.provenance.json", "r10_hier_const.json",
                     "r10_hier_const.json.md5", "wp10_chain.status"], names
    rec = json.loads((rig.out / "hier_aux_record.json").read_text())
    amd5 = hashlib.md5((rig.out / "r10_hier_aux.npz").read_bytes()).hexdigest()
    cmd5 = hashlib.md5((rig.out / "r10_hier_const.json").read_bytes()).hexdigest()
    assert rec["outputs"]["launch_values"] == {"_R10S3_HIER_CONST_MD5": cmd5} and rec["outputs"]["aux"]["md5"] == amd5
    assert rec["tools_commit"] == "b" * 40 and rec["inputs"]["v9_release"]["md5"] == rig.v9md5 and rec["inputs"]["n_v2ep"] == 20
    assert rec["timing"]["episodes"] == 5 and "--limit 5" in rec["argv"]["timing"] and "--limit" not in rec["argv"]["aux"]
    assert "--aux" in rec["argv"]["hier"] and "--lat-variant a" in rec["argv"]["hier"]
    # the const table was built from THE aux file of this run (its md5 is in the table), the full one, not the timing run's
    tab = (rig.out / "r10_hier_const.json").read_text()
    assert f"auxmd5={amd5}" in tab and "lat=a" in tab and f"v9={rig.v9md5}" in tab
    assert "limit=all" in (rig.out / "r10_hier_aux.npz").read_text()
    st = (rig.out / "hier_aux_chain.status").read_text()
    assert st.rstrip().endswith(f"ZZHIERAUX-DONE aux_md5={amd5} const_md5={cmd5} record={rig.out.as_posix()}/hier_aux_record.json")
    assert not list(rig.out.glob(".hieraux_work.*"))
    assert "fail" not in st.lower() and "error" not in st.lower()          # a watcher must not match a progress line
    assert (rig.out / "wp10_chain.status").read_text().count("ZZWP10-DONE") == 1       # the WP10 status is only read, never written


def test_a_failed_producer_keeps_the_work_dir_and_installs_nothing(rig):
    rig.wp10_done()
    p = rig.run_chain("RUN", FAKE_AUX_FAIL="1")
    assert p.returncode == 14 and "ZZHIERAUX-REFUSE_timing_failed" in p.stdout
    assert list(rig.out.glob(".hieraux_work.*")) and not (rig.out / "r10_hier_aux.npz").exists() and not (rig.out / "r10_hier_const.json").exists()


def _scenario_waits(rig, chain):
    """True iff the chain builds NOTHING while (a) the WP10 status holds no ZZWP10-DONE, and (b) a trainer process runs; and proceeds once both clear."""
    rig.out.mkdir(parents=True, exist_ok=True)
    rig.wp10.write_text("r10s3_wp10_chain mode=RUN\nZZWP10-STEP wait_wps_run t=0s\n")
    proc = rig.popen("RUN", chain=chain)
    try:
        time.sleep(4)
        waited_wp10 = proc.poll() is None and not any(n.startswith("r10_") for n in outputs(rig))
        rig.wp10_done(); rig.start_trainer()
        time.sleep(4)
        waited_tr = proc.poll() is None and not any(n.startswith("r10_") for n in outputs(rig))
        rig.stop_trainer()
        out, _ = proc.communicate(timeout=60)
        proceeded = proc.returncode == 0 and "ZZHIERAUX-DONE" in out and (rig.out / "r10_hier_const.json").exists()
        return waited_wp10, waited_tr, proceeded
    finally:
        if proc.poll() is None:
            proc.kill(); proc.communicate()


def test_run_waits_for_the_wp10_chain_and_for_trainer_exit(rig):
    assert _scenario_waits(rig, CHAIN) == (True, True, True)


def test_wait_times_out_with_a_named_refusal(rig):
    p = rig.run_chain("RUN", WAIT_MAX_SEC="2")                    # no WP10 status at all
    assert p.returncode == 12 and "ZZHIERAUX-REFUSE_wait_timeout" in p.stdout and not any(n.startswith("r10_") for n in outputs(rig))


def test_trainer_match_ignores_other_processes(rig):
    rig.wp10_done()
    d = rig.proc / "77"; d.mkdir(); (d / "cmdline").write_bytes(b"/usr/bin/vim\0notes_refc_v3.txt\0")
    assert rig.run_chain("RUN").returncode == 0


def _mutant(tmp: Path, old: str, new: str) -> Path:
    src = CHAIN.read_text(encoding="utf-8")
    assert src.count(old) == 1, old
    m = tmp / "mutant_chain.sh"
    m.write_bytes(src.replace(old, new).encode("utf-8"))
    return m


def test_RED_wait_that_ignores_the_wp10_chain_is_caught(rig, tmp_path):
    m = _mutant(tmp_path, "if ! wp10_done; then st \"ZZHIERAUX-STEP wait_wp10_chain t=${t}s\"", "if false; then st \"ZZHIERAUX-STEP wait_wp10_chain t=${t}s\"")
    res = _scenario_waits(rig, m)
    assert res[0] is False, res


def test_RED_wait_that_ignores_the_trainer_process_is_caught(rig, tmp_path):
    m = _mutant(tmp_path, "elif pid=$(trainer_running); then", "elif false; then")
    res = _scenario_waits(rig, m)
    assert res[1] is False, res


def test_RED_a_const_built_from_the_timing_aux_would_be_caught(rig, tmp_path):
    """The const builder is pointed at the aux file of THIS run: mutate it to the timing file and the 'auxmd5 = the installed aux' check of the full-chain test must break."""
    rig.wp10_done()
    m = _mutant(tmp_path, 'HCMD=$(hier_cmd "$WORK/$CONST_NAME" "$WORK/$AUX_NAME")', 'HCMD=$(hier_cmd "$WORK/$CONST_NAME" "$WORK/timing_aux.npz")')
    p = rig.run_chain("RUN", chain=m)
    assert p.returncode == 16 and "ZZHIERAUX-REFUSE_hier_build_rc" in p.stdout and not (rig.out / "r10_hier_const.json").exists()
