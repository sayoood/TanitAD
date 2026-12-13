"""Locates this kit and the repo-shaped export; builds the FAKE THOR ROOT the guard tests run on (the kit assembled by code/kit2_layout.py with `R=` pointed at a temp dir, every pin that names a real
Thor file re-pointed at a fake file of the same role). Nothing here touches a real Thor path, GPU or network."""
import hashlib
import os
import shutil
import stat
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
KIT = os.path.abspath(os.path.join(HERE, ".."))
INC = os.path.abspath(os.path.join(KIT, ".."))
BASH = os.environ.get("THOR_BASH") or ("C:/Program Files/Git/bin/bash.exe" if os.path.exists("C:/Program Files/Git/bin/bash.exe") else shutil.which("bash"))   # NEVER a bare `bash`: it can be WSL
PYEXE = sys.executable
sys.path.insert(0, os.path.join(KIT, "code"))
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import kit2_layout as L  # noqa: E402

STEP_BEV = 21837
COMMIT = "3ef9b2a93ecbc6a1161a55871390ab32ad2e0f0e"
C12 = COMMIT[:12]


def blob1(b):
    return hashlib.sha1(b"blob %d\0" % len(b) + b).hexdigest()


def sub(path, old, new, n=1):
    s = open(path, "rb").read().decode("utf-8")
    assert s.count(old) == n, (path, old, s.count(old))
    open(path, "wb").write(s.replace(old, new).encode("utf-8"))


def wr(p, text="x\n"):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "wb") as f:
        f.write(text.encode("utf-8") if isinstance(text, str) else text)


def full_state(root):
    """Everything both runners need for a DRY run with no refusal other than the apt-python checks the Windows dev box cannot satisfy."""
    R = root / "r8ns"
    NTD, N, C = R / "nt", R / "navtrain", R / "code"
    wr(str(NTD / "AMENDMENT_ACK_THOR_XTAC.txt"), "go (test)\n")
    wr(str(NTD / "GO_SCRRW.txt"), "go (test)\n")
    for f in (NTD / "runs" / "nt-a1-s0" / "ckpt_ema_12478.pt", NTD / "runs" / "nt-r10scr-s0" / f"ckpt_ema_{STEP_BEV}.pt", N / "NAVTRAIN_SAMPLE_TOKENS.json", N / "inputs" / "navtrain_sample_inputs.json.gz",
              C / "tree" / "taniteval" / "taniteval" / "bench" / "navsim" / "bridge.py", C / "tree" / "taniteval" / "adapters" / "navsim_ci.py", NTD / "runs" / "nt-r10scr-s0" / "config.json"):
        wr(str(f))
    os.makedirs(N / "nsexp" / "r8sel_navtrain" / "metric_cache_navtrain_sample", exist_ok=True)
    wr(str(NTD / "runs.d" / "nt-r10scr-s0.env"), f"#!/bin/bash\nexport COMMIT={COMMIT}\n")
    # the installed attribution tree: ONE small list (the kit copy is rewritten to it), one patched file
    tree = C / f"tree_r10_r10scr_{C12}_attr"
    patched, other, ovr = "stack/tanitad/refs/refcv10_scorer.py", "stack/tanitad/x.py", "stack/ops/refcv8nt_eval_remap_thor.json"
    files = {patched: b"patched\n", other: b"other\n", ovr: b'{"a": "/x"}\n'}
    lines = []
    for rel, d in files.items():
        wr(str(tree / rel), d)
        lines.append(f"{hashlib.sha256(d).hexdigest()} {rel}\n")
    wr(str(tree / "TREE_COMMIT.txt"), f"{COMMIT} attr tree (test)\n")
    # the per-arm battery dir (byte copy of the override) and the base one
    batt = C / "batt"
    wr(str(batt / "r8_repoint.py"), "rp\n")
    wr(str(batt / "refcv8_eval_remap_devbox.json"), "base\n")
    bb = C / f"batt_r10_r10scr_{C12}"
    wr(str(bb / "r8_repoint.py"), "rp\n")
    wr(str(bb / "refcv8_eval_remap_devbox.json"), files[ovr])
    wr(str(bb / "BATT_ORIGIN.txt"), "test\n")
    # the REFe subset
    rd = NTD / "r10_code"
    wr(str(rd / "navsim_pdm_targets.py"), "pdm\n")
    wr(str(rd / "navsim_dac.py"), "dac\n")
    # a stub NAVSIM v1.1 python that imports fine
    stub = root / "navpy.sh"
    wr(str(stub), "#!/bin/bash\nexit 0\n")
    os.chmod(stub, os.stat(stub).st_mode | stat.S_IEXEC)
    return {"lines": lines, "patched": patched, "files": files, "stub": stub, "tree": tree}


PYSTUB = r"""#!/bin/bash
args="$*"
case "$args" in *r8ns_cuda_controls.py*) echo '{}' > "${@: -1}"; exit 0;; esac
if [ "$1" = -c ]; then
  case "$2" in
    *K0_pass*) echo "${STUB_K0:-True}"; exit 0;;
    *KD_pass*) echo "${STUB_KD:-False}"; exit 0;;
    *acquire*) echo "${STUB_TOKEN:-tok123}"; exit 0;;
    *"len(json.load"*) echo 20; exit 0;;
    *"assert m.get('partial')"*) exit ${STUB_POST:-0};;
    *) exit 0;;
  esac
fi
case "$args" in *r10_reach_attr.py*)
  while [ $# -gt 0 ]; do case $1 in --out) o=$2;; --out-attr) oa=$2;; esac; shift; done
  mkdir -p "$(dirname "$o")"; echo "{\"verdict\": \"${STUB_REACH:-PASS}\"}" > "$o"; echo "{\"verdict\": \"${STUB_REACH_ATTR:-PASS}\"}" > "$oa"; exit 0;; esac
exit 0
"""


def apply_mutation(kit, spec):
    """THOR_MUTATE=<dest file>:<line>:<k> -- neutralise the k-th refusal site on that line of the FAKE kit copy (code/mutate_refusals.py defines a site; it becomes `:`)."""
    import mutate_refusals as M
    f, ln, k = spec.rsplit(":", 2)
    p = kit / f
    lines = open(p, "rb").read().decode("utf-8").split("\n")
    t = lines[int(ln) - 1]
    m = M.sites(t)[int(k)]
    lines[int(ln) - 1] = t[:m.start()] + ":" + t[m.end():]
    open(p, "wb").write("\n".join(lines).encode("utf-8"))


@pytest.fixture
def fake(tmp_path):
    kit = tmp_path / "kit"
    L.assemble(INC, str(kit))
    root = tmp_path
    st = full_state(root)
    envf = kit / "x2x3" / "x2x3_env.sh"
    sub(envf, "R=/home/nvidia/r8ns; C=$R/code", "R=" + (root / "r8ns").as_posix() + "; C=$R/code")
    # re-point the pins that name real Thor files
    te = kit / "thor_env.sh"
    f = st["files"]
    sub(te, "R10_ATTR_PATCH_SHA256=404c34570fa21e0446b5aa0151bb463498da56cffa348262a25bcf7983f47a2d", "R10_ATTR_PATCH_SHA256=" + hashlib.sha256(f[st["patched"]]).hexdigest())
    sub(te, "REFE_BLOB_PDM_TARGETS=f778e56e7220754cddf15176c356914d6753b339", "REFE_BLOB_PDM_TARGETS=" + blob1(b"pdm\n"))
    sub(kit / "thor_prep2.sh", "1884fee71508e8828d4642e81c665c9bb2a8c846", blob1(b"dac\n"))
    wr(str(kit / "blobs" / "scrrw_attr_tree_sha256.tsv"), "".join(st["lines"]))
    # the Windows dev box has no apt python at /usr/bin/python3: the shim check is switched off in THIS fake copy only (the real file is blob-pinned in test_sample_kit.py)
    sub(kit / "thor_common.sh", "pc_shim() {   # THOR:", "pc_shim() { return 0; }\npc_shim_real() {   # THOR:")
    # the fake checkpoints are b"x\n": pin their md5 where the kit names the real ones
    fm = hashlib.md5(b"x\n").hexdigest()
    for fn, old_pin in (("thor_env.sh", "A1_MD5_PIN=0dcb5056cde01233cb43185d52cb0118"), ("thor_env.sh", "R10_MD5_PIN=d82a1befde0d9ffe67092ed1aaefc850")):
        sub(kit / fn, old_pin, old_pin.split("=")[0] + "=" + fm)
    sub(kit / "thor_scrrw_dump.sh", "R10_MD5_PIN=d82a1befde0d9ffe67092ed1aaefc850", "R10_MD5_PIN=" + fm)
    sub(kit / "thor_xtac.sh", "0dcb5056cde01233cb43185d52cb0118", fm, 2)
    # a stub tanitad-train python and the GPU lock tools
    sub(envf, "PY=/home/nvidia/venvs/tanitad-train/bin/python", "PY=" + (root / "pystub.sh").as_posix())
    wr(str(root / "pystub.sh"), PYSTUB)
    os.chmod(root / "pystub.sh", 0o755)
    wr(str(root / "fakebin" / "flock"), '#!/bin/bash\n[ "$1" = -n ] && exit 1\nshift 2\nexec "$@"\n')
    os.chmod(root / "fakebin" / "flock", 0o755)
    wr(str(root / "fakebin" / "nvidia-smi"), "#!/bin/bash\nexit 0\n")      # the dev box has a real GPU: no compute app may show up in the fake
    os.chmod(root / "fakebin" / "nvidia-smi", 0o755)
    mut = os.environ.get("THOR_MUTATE")
    if mut:
        apply_mutation(kit, mut)
    # a stub df (the dev box's C: has < 15 GB), and an empty fake /proc
    fb = root / "fakebin"
    wr(str(fb / "df"), "#!/bin/bash\necho Avail\necho \" ${STUB_DF:-99}G\"\n")
    os.chmod(fb / "df", 0o755)
    msys = "/" + fb.as_posix()[0].lower() + fb.as_posix()[2:] if fb.as_posix()[1:2] == ":" else fb.as_posix()   # C:/x -> /c/x (a colon would split PATH)
    wr(str(root / "benv.sh"), 'export PATH="' + msys + ':$PATH"\n')
    (root / "proc").mkdir()
    return root


def run(fake, script, *args, env_extra=None, timeout=180, drop=(), bounded=0):
    env = {k: v for k, v in os.environ.items() if k not in ("THOR_QUEUE_DRY", "NTD_OVERRIDE", "THOR_Q2_WAIT_Q1", *drop)}
    env.update(THOR_KIT=(fake / "kit").as_posix(), PROC_ROOT=(fake / "proc").as_posix(), NV_PY=(fake / "navpy.sh").as_posix(),
               BASH_ENV=(fake / "benv.sh").as_posix())      # Git bash puts /usr/bin first whatever PATH says: BASH_ENV puts the stubs (df, flock) in front, inside every bash the kit starts
    env.update(env_extra or {})
    pre = ["C:/Program Files/Git/usr/bin/timeout.exe", "-k", "2", str(bounded)] if bounded else []   # a mutated wait loop would never end: GNU timeout ends the whole msys tree
    return subprocess.run([*pre, BASH, (fake / "kit" / script).as_posix(), *args], capture_output=True, text=True, encoding="utf-8", errors="replace", env=env, timeout=timeout)


def refusals(out):
    return [x.split()[1] for x in out.splitlines() if x.startswith("DRY_WOULD_REFUSE ")]


RESIDUAL = {"ZZREFUSE_syspy_shim_not_first", "ZZREFUSE_syspy_versions", "ZZREFUSE_syspy_polluted"}   # the Windows dev box has no /usr/bin/python3 apt python
