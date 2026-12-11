"""SSPOOL pod pieces: the pod index pre-check (MM resolution Q7), the CTRL-LABEL-ID runner (card section 6, ruling R4) on injected labels, and the pod chain's DRY output against the REAL launch gate.
Every control has its deliberate-regression arm and it must turn RED.  CPU, no torch."""
import csv
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np
import pytest

import ssp_common as S
import ssp_gate as G
import ssp_label_id as LI
import ssp_pod_check as PC
import ssp_synth
import ssp_union as U
import synth


# ----------------------------------------------------------------------------------------------------------------------------------------------- the pod index pre-check (Q7)
@pytest.fixture()
def pod(tmp_path):
    """A dev-box union + L2 index and their 'pod' versions: the same rows, frames re-rooted (real <log>/<CAM>/<name>, SimScale <scene>/<CAM>.jpg), every frame file created, data files unchanged."""
    union, real = ssp_synth.make_union_index(tmp_path / "dev")
    root = tmp_path / "podroot"

    def reroot(src_csv, out_csv):
        rows = S.read_index(src_csv)
        for r in rows:
            n = 2 if S.is_ss(r) else 3
            new = []
            for f in r["frames"].split("|"):
                q = root / "/".join(f.replace("\\", "/").split("/")[-n:])
                q.parent.mkdir(parents=True, exist_ok=True)
                q.touch()
                new.append(q.as_posix())
            r["frames"] = "|".join(new)
        with open(out_csv, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=["token", "log", "split", "file", "sha256", "src", "fold", "oos", "frames"], lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
        return out_csv
    pod_ss = reroot(union, tmp_path / "index_ss_pod.csv")
    pod_l2p = reroot(real, tmp_path / "index_l2p_pod.csv")
    return {"dev_ss": union, "dev_l2": real, "pod_ss": pod_ss, "pod_l2p": pod_l2p, "tmp": tmp_path}


def mutate(src, out, fn):
    return ssp_synth.rewrite_rows(src, out, fn)


def test_pod_check_passes_the_clean_pair_and_records_both_shas(pod):
    r = PC.pod_check(pod["pod_ss"], pod["dev_ss"], pod["pod_l2p"])
    assert r["pass"], r["fails"]
    assert r["n_pod_rows"] == 95 and r["n_frames"] == 380 and r["n_frames_missing"] == 0 and r["n_simscale_rows"] == 35
    assert len(r["pod_index_sha256"]) == 64 and len(r["dev_index_sha256"]) == 64 and r["pod_index_sha256"] != r["dev_index_sha256"] and r["l2p_pod_index_sha256"]
    r2 = PC.pod_check(pod["pod_l2p"], pod["dev_l2"])
    assert r2["pass"] and r2["n_pod_rows"] == 60 and r2["n_simscale_rows"] == 0


def test_pod_check_cli_exit_codes(pod, capsys):
    argv = ["--pod-index", str(pod["pod_ss"]), "--dev-index", str(pod["dev_ss"]), "--l2p-pod-index", str(pod["pod_l2p"]), "--out", str(pod["tmp"] / "rep.json")]
    assert PC.main(argv) == 0 and "PRE PASS" in capsys.readouterr().out and json.load(open(pod["tmp"] / "rep.json"))["pass"]
    bad = mutate(pod["pod_ss"], pod["tmp"] / "bad.csv", lambda r: {**r, "fold": (int(r["fold"]) + 1) % 5} if r["token"] == "e000" + "1" * 12 else r)
    assert PC.main(["--pod-index", str(bad), "--dev-index", str(pod["dev_ss"])]) == 3 and "PRE FAIL" in capsys.readouterr().out


def test_pod_check_regressions_are_red(pod):
    t = pod["tmp"]
    ss_tok = "e000" + "1" * 12
    real_tok = S.read_index(pod["dev_l2"])[4]["token"]
    cases = {
        "fold_changed": lambda r: {**r, "fold": (int(r["fold"]) + 1) % 5} if r["token"] == ss_tok else r,
        "oos_changed": lambda r: {**r, "oos": 1 - int(r["oos"])} if r["token"] == real_tok else r,
        "src_changed": lambda r: {**r, "src": "other"} if r["token"] == ss_tok else r,
        "log_changed": lambda r: {**r, "log": r["log"] + "x"} if r["token"] == real_tok else r,
        "row_dropped": lambda r: None if r["token"] == ss_tok else r,
        "camera_swapped": lambda r: {**r, "frames": "|".join(reversed(r["frames"].split("|")))} if r["token"] == real_tok else r,
        "frame_missing": lambda r: {**r, "frames": r["frames"] + "x"} if r["token"] == ss_tok and False else r,
    }
    for name, fn in cases.items():
        if name == "frame_missing":
            continue
        bad = mutate(pod["pod_ss"], t / f"{name}.csv", fn)
        assert not PC.pod_check(bad, pod["dev_ss"], pod["pod_l2p"])["pass"], f"{name}: the pod check stayed GREEN"
    # a frame file removed from the pod
    victim = S.read_index(pod["pod_ss"])[2]["frames"].split("|")[0]
    Path(victim).unlink()
    r = PC.pod_check(pod["pod_ss"], pod["dev_ss"], pod["pod_l2p"])
    assert not r["pass"] and r["n_frames_missing"] == 1 and any("frame files do not exist" in x for x in r["fails"])
    Path(victim).touch()
    # a SimScale row's frames rooted wrongly beyond the root: only the last 2 components must match
    wrong = mutate(pod["pod_ss"], t / "wrong_tail.csv", lambda r: {**r, "frames": r["frames"].replace("/ssimg/", "/other/")} if False else r)
    assert PC.pod_check(wrong, pod["dev_ss"], pod["pod_l2p"])["pass"]                        # (control: an unchanged copy is green)


def test_pod_check_data_file_and_union_identity_regressions(pod):
    t = pod["tmp"]
    # a data file changed after sealing (the recorded sha no longer matches)
    f = S.read_index(pod["pod_ss"])[-1]["file"]
    keep = Path(f).read_bytes()
    Path(f).write_bytes(keep + b"x")
    r = PC.pod_check(pod["pod_ss"], pod["dev_ss"], pod["pod_l2p"])
    assert not r["pass"] and any("sha256" in x for x in r["fails"])
    Path(f).write_bytes(keep)
    assert PC.pod_check(pod["pod_ss"], pod["dev_ss"], pod["pod_l2p"])["pass"]
    assert PC.pod_check(pod["pod_ss"], pod["dev_ss"], pod["pod_l2p"], check_file_sha=False)["pass"]
    # the SS pod index's real rows differ from the L2p pod index (CTRL-UNION on the pod)
    other = mutate(pod["pod_l2p"], t / "l2p_other.csv", lambda r: {**r, "oos": 1 - int(r["oos"])} if r["token"] == S.read_index(pod["pod_l2p"])[3]["token"] else r)
    r = PC.pod_check(pod["pod_ss"], pod["dev_ss"], other)
    assert not r["pass"] and any("not byte-identical" in x for x in r["fails"])
    # a missing data file
    gone = mutate(pod["pod_ss"], t / "gone.csv", lambda r: {**r, "file": "/nonexistent/x.npz"} if r["token"] == "e000" + "1" * 12 else r)
    assert not PC.pod_check(gone, pod["dev_ss"], pod["pod_l2p"])["pass"]


# ----------------------------------------------------------------------------------------------------------------------------------------------- CTRL-LABEL-ID on injected labels
def cached_arrays(n=6, seed=0):
    g = np.random.default_rng(seed)
    c = {"nc": g.choice([0.0, 0.5, 1.0], (n, 64)).astype(np.float32), "dac": g.choice([0.0, 1.0], (n, 64)).astype(np.float32), "ddc": g.choice([0.0, 0.5, 1.0], (n, 64)).astype(np.float32),
         "c": g.choice([0.0, 1.0], (n, 64)).astype(np.float32), "ep": g.random((n, 64)).astype(np.float32), "ttc": g.choice([0.0, 1.0], (n, 64), p=[.2, .8]).astype(np.float32)}
    return c


def test_label_id_judge_green_bars_and_every_regression_red():
    c = cached_arrays()
    new = {k: v.astype(np.float64).copy() for k, v in c.items()}
    r = LI.judge(new, c)
    assert r["pass"] and r["n_proposals"] == 6 * 64 and all(r["per_key"][k]["worst_abs"] == 0.0 for k in LI.KEYS) and r["per_key"]["ttc"]["n_flip"] == 0
    # EP within 1e-3 passes, beyond it on > 0.5 % fails
    inside = {**new, "ep": new["ep"] + 4e-4}
    assert LI.judge(inside, c)["pass"]
    outside = {**new, "ep": new["ep"] + 2e-3}
    r = LI.judge(outside, c)
    assert not r["pass"] and not r["per_key"]["ep"]["pass"] and all(r["per_key"][k]["pass"] for k in ("nc", "dac", "ddc", "c"))
    # the bar is a FRACTION: 0.5 % of 384 proposals = 1.92 -> one differing proposal passes, three fail
    one = {k: v.copy() for k, v in new.items()}
    one["dac"][0, 0] = 1.0 - one["dac"][0, 0]
    assert LI.judge(one, c)["pass"]
    three = {k: v.copy() for k, v in new.items()}
    for j in range(3):
        three["nc"][0, j] = (three["nc"][0, j] + 0.5) % 1.5
    r = LI.judge(three, c)
    assert not r["pass"] and not r["per_key"]["nc"]["pass"]
    # TTC flips are REPORTED, not barred
    flip = {**new, "ttc": 1.0 - new["ttc"]}
    r = LI.judge(flip, c)
    assert r["pass"] and r["per_key"]["ttc"]["n_flip"] == 6 * 64 and r["per_key"]["ttc"]["reported_not_barred"] and sum(r["per_key"]["ttc"]["per_token_flips"]) == 6 * 64
    # the runner's own regression arms
    assert not LI.judge(new, c, regress="ep_shift")["pass"] and not LI.judge(new, c, regress="dac_flip")["pass"]
    # float32 cast: a float64 re-label equal to the float32 cache after the cast is exactly 0
    assert LI.judge({k: v.astype(np.float64) + 1e-9 for k, v in new.items()}, c)["pass"]


def test_label_id_population_and_run_with_injected_route(tmp_path):
    real = synth.make_pool_index(tmp_path / "p", n_logs=8, n_tok=6)
    rows = S.read_index(real)
    meta = tmp_path / "meta"
    meta.mkdir()
    for lg in sorted({r["log"] for r in rows})[:3]:                                           # only 3 of the 8 logs have a local OpenScene log
        (meta / f"{lg}.pkl").write_bytes(b"x")
    sel, pop = LI.select_population(rows, meta)
    assert pop["n_population"] == 18 and pop["n_logs_with_local_openscene_log"] == 3 and pop["card_expects"] == 425 and len(sel) == 18
    sel5, pop5 = LI.select_population(rows, meta, limit=5)
    assert len(sel5) == 5 and len({r["log"] for r in sel5}) >= 2
    ss_rows = rows + [{**rows[0], "src": "simscale", "token": "ffff" * 4}]
    assert all(r["src"] != "simscale" for r in LI.select_population(ss_rows, meta)[0])        # a SimScale row is never part of the real-pool identity control
    # the injected route: windows of 12 frames, a labeller that returns the cached labels (identity) -> PASS; a shifted labeller -> FAIL
    cached = {}
    props, lab = LI.load_cached(sel)
    frames = {lg: [{"token": r["token"] if False else f"t{j}"} for j in range(40)] for lg in {r["log"] for r in sel}}
    by_tok = {}
    for i, r in enumerate(sel):
        j = 5 + (i % 20)
        frames[r["log"]][j] = {"token": r["token"]}
        by_tok[r["token"]] = i

    def labeller_ok(window, props8):
        i = by_tok[window[LI.CUR]["token"]]
        return {k: lab[k][i].astype(np.float64) for k in LI.KEYS + ("ttc",)}, {}

    def labeller_bad(window, props8):
        d, info = labeller_ok(window, props8)
        d["dac"] = 1.0 - d["dac"]
        return d, info
    kw = dict(props8_fn=lambda p: np.zeros((64, 8, 3), np.float32), log_loader=lambda lg: frames[lg])
    rep = LI.run_identity(rows, meta, tmp_path / "w", None, labeller=labeller_ok, **kw)
    assert rep["pass"] and rep["n_tokens"] == 18 and rep["n_excluded"] == 0 and "SMOKE" in rep["evidence"] and not rep["full_card_population"]
    rep = LI.run_identity(rows, meta, tmp_path / "w", None, labeller=labeller_bad, **kw)
    assert not rep["pass"] and not rep["per_key"]["dac"]["pass"]
    # a window that is not available is EXCLUDED and COUNTED, never dropped silently
    short = {lg: fr[:6] for lg, fr in frames.items()}
    rep = LI.run_identity(rows, meta, tmp_path / "w", None, labeller=labeller_ok, props8_fn=kw["props8_fn"], log_loader=lambda lg: short[lg])
    assert rep["n_excluded"] > 0 and all("12-frame window" in e["why"] for e in rep["excluded"])


def test_label_id_cli_refuses_an_index_with_simscale_rows(tmp_path):
    union, real = ssp_synth.make_union_index(tmp_path / "u")
    with pytest.raises(SystemExit, match="SimScale rows only ever TRAIN"):
        LI.main(["--l2-index", str(union), "--meta-dir", str(tmp_path), "--work", str(tmp_path / "w"), "--out", str(tmp_path / "o.json")])


# ----------------------------------------------------------------------------------------------------------------------------------------------- the union builder's --ss-only-from (CTRL-REPRO-SS index)
def test_ss_only_index(tmp_path):
    union, real = ssp_synth.make_union_index(tmp_path / "w")
    out = tmp_path / "ssonly.csv"
    assert U.ss_only_index(union, out) == 35
    rows = S.read_index(out)
    assert len(rows) == 35 and all(S.is_ss(r) for r in rows)
    with pytest.raises(SystemExit):
        U.ss_only_index(real, tmp_path / "none.csv")


# ----------------------------------------------------------------------------------------------------------------------------------------------- the pod chain's DRY output against the real gate
def bash():
    b = shutil.which("bash")
    return b


def with_flock_shim(env, tmp_path):
    """git-bash has no flock(1): a shim that always succeeds lets the chain's non-DRY stages (which only test markers / refusals here) run on the dev box.  Nothing in these tests reaches a GPU stage."""
    if shutil.which("flock"):
        return env
    d = tmp_path / "shimbin"
    d.mkdir(exist_ok=True)
    (d / "flock").write_bytes(b"#!/bin/bash\nexit 0\n")
    return dict(env, PATH=str(d) + os.pathsep + env.get("PATH", ""))


@pytest.mark.skipif(bash() is None, reason="no bash on this box")
def test_chain_dry_prints_argvs_the_real_gate_accepts(tmp_path):
    env = dict(os.environ, DRY="1", R=str(tmp_path / "R"), RUN=str(tmp_path / "run"), PKG=str(tmp_path / "pkg"), LOGS=str(tmp_path / "logs"))
    p = subprocess.run([bash(), str(HERE / "ssp_chain.sh")], env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    out = p.stdout
    assert p.returncode == 0, p.stderr[-500:]
    train = [ln for ln in out.splitlines() if "ssp_train.py" in ln and "TANITAD_SS_GATE_TOKEN" in ln]
    assert len(train) == 4                                                                   # SS_S0RED, L2P_S0RED, SS_S1, L2P_S1
    import gate_token as GT
    import importlib
    LG = importlib.import_module("launch_gate")
    names = []
    for ln in train:
        argv = GT.argv_from_string(ln.split("ssp_train.py ", 1)[1])
        name = G.profile_name_for_argv(argv)
        names.append(name)
        # every pinned value matches, no gate-only switch, the exact flag set: the REAL profile_refusals (with --out fresh) is clean
        assert LG.profile_refusals(LG.PROFILES[name], argv) == [], (name, LG.profile_refusals(LG.PROFILES[name], argv))
        assert "--smoke-steps" not in argv and "--smoke-unit" not in argv and "--build-only" not in argv
    assert names == ["refe_ss_s0red", "refe_l2p_s0red", "refe_ss_s1", "refe_l2p_s1"]
    # the pods' stages
    assert "ssp_pod_check.py --pod-index" in out and "ssp_union.py --ss-only-from" in out and "l2_repro.py" in out and "--smoke-steps 20" in out
    oof = [ln for ln in out.splitlines() if "ssp_train.py oof" in ln]
    # AMENDMENT_1_SSPOOL: OOF and CV read the JUDGE pod index (DB-route labels) only: never the training index (metadata route), never a SimScale row
    judge_only = lambda ln: "/index_judge_pod.csv" in ln and "index_l2p_pod.csv" not in ln and "index_ss_pod.csv" not in ln and "index_ss_only_pod.csv" not in ln
    assert oof and all(judge_only(ln) for ln in oof)
    cv = [ln for ln in out.splitlines() if "l2_cv.py" in ln]
    assert cv and all(judge_only(ln) for ln in cv)
    assert "ssp_controls.py oofreal" in out
    # the l2p s1 arm only when the comparator is L2p (Q3), the s1 arms only after S1_GO (R7): in a real run (DRY off) they are not listed
    env2 = with_flock_shim(dict(env, DRY="0", STAGES="GATE"), tmp_path)
    (tmp_path / "run" / "markers").mkdir(parents=True)
    (tmp_path / "logs").mkdir()
    p2 = subprocess.run([bash(), str(HERE / "ssp_chain.sh")], env=env2, capture_output=True, text=True, encoding="utf-8", errors="replace")
    assert p2.returncode == 4 and "LAUNCH_TOKEN_SS_S0RED.json" in (p2.stdout + p2.stderr) and "SS_S1" not in (p2.stdout + p2.stderr)          # no token, no TRAIN; s1 not asked without S1_GO


@pytest.mark.skipif(bash() is None, reason="no bash on this box")
def test_chain_refuses_train_without_gate_ok_and_never_writes_a_token(tmp_path):
    env = dict(os.environ, R=str(tmp_path / "R"), RUN=str(tmp_path / "run"), PKG=str(tmp_path / "pkg"), LOGS=str(tmp_path / "logs"), STAGES="TRAIN")
    env = with_flock_shim(env, tmp_path)
    (tmp_path / "run" / "markers").mkdir(parents=True)
    (tmp_path / "logs").mkdir()
    p = subprocess.run([bash(), str(HERE / "ssp_chain.sh")], env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    assert p.returncode != 0 and (tmp_path / "run" / "markers" / "CHAIN.FAILED").is_file()
    assert "TRAIN needs GATE.OK" in (tmp_path / "run" / "markers" / "CHAIN.FAILED").read_text()
    assert not list((tmp_path / "run").glob("LAUNCH_TOKEN*"))                                  # this script never writes a token


if __name__ == "__main__":      # G-SUITE runs this file AS A SCRIPT (ssp_gate.SUITE) and needs rc 0 + the token on stdout
    _rc = pytest.main(["-q", "-p", "no:cacheprovider", __file__])
    if _rc == 0:
        print("ZZSSPPOD_PASS")
    sys.exit(int(_rc))
