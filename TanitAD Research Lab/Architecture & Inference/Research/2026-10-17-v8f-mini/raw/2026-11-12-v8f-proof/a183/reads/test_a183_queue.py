"""Tests of box2_a183_queue.py (card ADD183 step 8): run table, per-arm eval cache, identity check with its deliberate-regression arms, wrong-ckpt-sha refusal.
Run: python -I -m pytest test_a183_queue.py   (needs rhacc10k/kit/box2_rhacc_queue.py: ACFAM_KIT)"""
import hashlib, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("ACFAM_KIT", "F:/TanitAD-scratch/v8proof/rhacc10k/kit")
sys.path.insert(0, HERE); sys.path.insert(0, os.environ["ACFAM_KIT"])
import pytest
import box2_a183_queue as A
import box2_rhacc_queue as Q

FAKE = {"ACX_INTW_s0": "a" * 64, "ACX_CTLrW_s0": "b" * 64, "ACX_INTW_s1": "c" * 64, "ACX_CTLrW_s1": "d" * 64}


@pytest.fixture(autouse=True)
def table(monkeypatch):
    monkeypatch.setattr(A, "SHA", dict(FAKE)); monkeypatch.setattr(Q, "CKPT_SHA", dict(FAKE))


def test_run_order_and_names():
    runs = A.runs_of(Q.ROOT)
    assert [r["arm"] for r in runs] == ["AC_INTW_s0", "AC_CTLrW_s0", "AC_INTW_s1", "AC_CTLrW_s1"]
    assert [r["ckpt"] for r in runs] == ["ACX_INTW_s0", "ACX_CTLrW_s0", "ACX_INTW_s1", "ACX_CTLrW_s1"]


def val(argv, flag):
    return argv[argv.index(flag) + 1]


def test_recipe_is_the_acfam_recipe_and_only_the_eval_cache_differs(monkeypatch):
    runs = A.runs_of(Q.ROOT)
    monkeypatch.setattr(Q, "ROWS", {"a": ("H_R0K", "RH", "R0", 0, None, "grid141", None)}); monkeypatch.setattr(Q, "ROW_ORDER", ("a",)); monkeypatch.setattr(Q, "MODEL_SEEDS", (0,))
    base = {r["arm"]: r for r in Q.build_runs(Q.ROOT)}      # ADD139's row a (H_R0K), same builder
    for r in runs:
        a = r["argv"]
        assert val(a, "--replan-steps") == "10" and val(a, "--nav") == "deadreckon" and val(a, "--scene") == "logged"
        assert val(a, "--schedule") == "periodic" and val(a, "--limit") == "causal" and val(a, "--readout") == "causal_g"
        assert val(a, "--acc-gain") == "0" and val(a, "--kappa-max") == "0.2" and "--path-exec" in a and "--rule-every" not in a and "--reader" not in a
        assert val(a, "--eval-grid").endswith("eval_grid_windows.json") and val(a, "--tracks") == "D:/tanitad/cache/native_tracks.pt"
        assert val(a, "--ckpt").endswith("inputs/%s/ckpt_last.pt" % r["ckpt"])
    # INT reads E1_s0's eval cache, CTLr the frozen encoder's re-encode; the two never share a cache
    assert {val(r["argv"], "--eval-cache") for r in runs if "INT" in r["arm"]} == {A.A183_ROOT + "/cache_E1_s0"}
    assert {val(r["argv"], "--eval-cache") for r in runs if "CTLr" in r["arm"]} == {A.A183_ROOT + "/cache_E0"}
    # everything but the arm-specific words equals a base row's argv (row 'a' H_R0K = the same R0 / readout K recipe)
    a0 = base["H_R0K_s0"]["argv"]
    r0 = runs[0]["argv"]
    skip = {"--ckpt", "--tag", "--out-dir", "--dump-ticks", "--readout-log", "--eval-cache"}
    def strip(av):
        o, i = [], 0
        while i < len(av):
            if av[i] in skip: i += 2; continue
            o.append(av[i]); i += 1
        return o
    assert strip(a0) == strip(r0)


def make_cache(tmp, enc, lora, n=3, rel=0.0, fails=None, c5=True, stats=True):
    d = tmp / ("cache_" + enc); (d / "eval" / "clips").mkdir(parents=True)
    rows, files = [], {}
    for i in range(n):
        p = d / "eval" / "clips" / ("c%d.pt" % i); p.write_bytes(b"clip%d" % i)
        m = hashlib.md5(p.read_bytes()).hexdigest(); rows.append({"clip": "c%d" % i, "md5": m}); files["c%d" % i] = {"md5": m}
    (d / "eval" / "manifest.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    ident = {"arm": enc, "lora_sha256": lora, "n_rows": n, "n_ok": n - len(fails or []), "fails": fails or [], "c5_every_field_but_pool4x10_identical": c5,
             "pool4x10_vs_source": {"rel_l2": rel} if stats else {}, "files": files}
    (d / "ADD176_EVAL_CACHE.json").write_text(json.dumps(ident))
    return str(d)


def test_cache_check_green_for_both_arms(tmp_path):
    assert A.check_eval_cache(make_cache(tmp_path, "E0", None, rel=0.0), "E0", n_eval=3) == []
    assert A.check_eval_cache(make_cache(tmp_path, "E1_s0", A.LORA_SHA, rel=0.4), "E1_s0", n_eval=3) == []


def test_cache_check_red_wrong_encoder(tmp_path):
    e0 = make_cache(tmp_path, "E0", None, rel=0.0); e1 = make_cache(tmp_path, "E1_s0", A.LORA_SHA, rel=0.4)
    p = A.check_eval_cache(e0, "E1_s0", n_eval=3)               # an INT run pointed at the frozen encoder's cache
    assert any(x.startswith("WRONG-ENCODER") for x in p) and any(x.startswith("WRONG-LORA") for x in p) and any(x.startswith("E1-NOT-SHIFTED") for x in p)
    p = A.check_eval_cache(e1, "E0", n_eval=3)                  # a CTLr run pointed at INT's cache
    assert any(x.startswith("WRONG-ENCODER") for x in p) and any(x.startswith("E0-NOT-FROZEN") for x in p)


@pytest.mark.parametrize("kw,tag", [({"lora": "0" * 64, "rel": 0.4}, "WRONG-LORA"), ({"rel": 0.01}, "E1-NOT-SHIFTED"), ({"rel": 0.4, "fails": [{"clip": "c0", "err": "x"}]}, "CLIPS"),
                                    ({"rel": 0.4, "c5": False}, "C5-NOT-TRUE"), ({"rel": 0.4, "stats": False}, "NO-POOL-STATS")])
def test_cache_check_red_each_defect(tmp_path, kw, tag):
    lora = kw.pop("lora", A.LORA_SHA)
    d = make_cache(tmp_path, "E1_s0", lora, **kw)
    assert any(x.startswith(tag) for x in A.check_eval_cache(d, "E1_s0", n_eval=3))


def test_cache_check_red_file_changed_or_missing(tmp_path):
    d = make_cache(tmp_path, "E1_s0", A.LORA_SHA, rel=0.4)
    open(d + "/eval/clips/c1.pt", "ab").write(b"x")
    assert any(x.startswith("MD5-MISMATCH") for x in A.check_eval_cache(d, "E1_s0", n_eval=3))
    os.remove(d + "/eval/clips/c2.pt"); os.remove(d + "/eval/clips/c1.pt")
    assert any(x.startswith("MISSING-CLIP") for x in A.check_eval_cache(d, "E1_s0", n_eval=3))
    assert A.check_eval_cache(str(tmp_path / "nowhere"), "E0")[0].startswith("NO-IDENTITY-FILE")


def test_preflight_refuses_cache_of_the_wrong_arm(tmp_path, monkeypatch):
    e0 = make_cache(tmp_path, "E0", None, rel=0.0)
    runs = A.runs_of(Q.ROOT)
    for r in runs: r["eval_cache"] = e0                          # every run, INT included, pointed at the E0 cache
    monkeypatch.setattr(A, "N_EVAL", 3)
    monkeypatch.setattr(A, "check_eval_cache", lambda c, e, verify_md5=True, n_eval=3, f=A.check_eval_cache: f(c, e, verify_md5, 3))
    with pytest.raises(Q.Stop) as ei:
        A.preflight_a183(Q.ROOT, runs)
    assert "WRONG-ENCODER" in str(ei.value) and "AC_INTW_s0" in str(ei.value)


def test_wrong_checkpoint_sha_refuses(tmp_path):
    root = str(tmp_path / "r"); P = Q.paths(root)
    for k in ("wrapper", "wrapper_pre", "tool", "grid141", "gridp30", "join"):
        os.makedirs(os.path.dirname(P[k]), exist_ok=True); open(P[k], "wb").write(b"x")
    runs = A.runs_of(root)
    for r in runs:
        p = Q.ckpt_path(root, r["ckpt"]); os.makedirs(os.path.dirname(p), exist_ok=True); open(p, "wb").write(b"not the checkpoint")
    for k in Q.CKPT_SHA:                                         # the base preflight also walks every table key: make all four present
        p = Q.ckpt_path(root, k); os.makedirs(os.path.dirname(p), exist_ok=True); open(p, "wb").write(b"not the checkpoint")
    with pytest.raises(Q.Stop) as ei:
        Q.preflight(root, runs, check_sha=True)
    assert str(ei.value).startswith("CKPT-SHA")
    # control: the same files with matching table entries pass the sha stage (then stop on the pinned tool sha, proving the ckpt stage was passed)
    for k in Q.CKPT_SHA:
        Q.CKPT_SHA[k] = hashlib.sha256(b"not the checkpoint").hexdigest()
    with pytest.raises(Q.Stop) as ei:
        Q.preflight(root, runs, check_sha=True)
    assert str(ei.value).startswith("PINNED-SHA")
