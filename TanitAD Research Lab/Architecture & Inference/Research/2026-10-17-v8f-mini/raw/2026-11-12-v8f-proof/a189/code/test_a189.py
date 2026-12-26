"""test_a189.py -- ADD189 build tests: the reader (names, planted worlds, controls, instrument identities) and the box-2 / dev-box tooling. CPU. Run:
  C:/Users/Admin/venvs/tanitad/Scripts/python.exe -m pytest -q --basetemp F:/TanitAD-scratch/v8proof/a189/tmp/bt F:/TanitAD-scratch/v8proof/a189/code/test_a189.py
The reader tests need out/STATES_CTLr_s0.npz and STATES_CTLr_s1.npz (reader_a189.py --extract)."""
import importlib, json, os, re, subprocess, sys
CODE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
for p in (CODE, CODE + "/box2"):
    if p not in sys.path:
        sys.path.insert(0, p)
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import numpy as np
import pytest
import reader_a189 as R

OUT = R.OUT
HAVE = all(os.path.isfile(f"{OUT}/STATES_CTLr_s{b}.npz") for b in (0, 1))
need_states = pytest.mark.skipif(not HAVE, reason="CTLr states not extracted")
_cache = {}


def states(b):
    if b not in _cache:
        _cache[b] = R.load_states(f"{OUT}/STATES_CTLr_s{b}.npz")
    return _cache[b]


def frame():
    if "fr" not in _cache:
        _cache["fr"] = R.Frame(states(0))
    return _cache["fr"]


# ------------------------------------------------------------------------------------------ the five names (enumeration)
def lb(tok, l1, l2, l3=-1.0):
    return {"TOK": {"s0": tok[0], "s1": tok[1]}, "L1": {"s0": l1[0], "s1": l1[1]}, "L2": {"s0": l2[0], "s1": l2[1]}, "L3": {"s0": l3, "s1": l3}}


def test_five_names_each_reachable_and_first_matching():
    pos, neg = 0.05, -0.05
    cases = [
        (False, lb((pos, pos), (pos, pos), (pos, pos)), "LEADSTATE-INVALID"),                  # a control fails: nothing else is read
        (True, lb((pos, pos), (pos, pos), (pos, pos)), "LEADSTATE-REACHES"),                   # first matching: L2 on both bases wins over L1 and the tokens
        (True, lb((neg, neg), (neg, neg), (pos, pos)), "LEADSTATE-REACHES"),                   # the card names L2 only; tokens and L1 need not be positive
        (True, lb((pos, pos), (pos, pos), (pos, neg)), "LEADSTATE-STOPS-AT-L1"),               # L2 positive on one base only is not "both bases"
        (True, lb((pos, pos), (pos, pos), (neg, neg)), "LEADSTATE-STOPS-AT-L1"),
        (True, lb((pos, pos), (pos, neg), (neg, neg)), "LEADSTATE-STOPS-AT-TOKENS"),
        (True, lb((pos, pos), (neg, neg), (neg, neg)), "LEADSTATE-STOPS-AT-TOKENS"),
        (True, lb((pos, neg), (neg, neg), (neg, neg)), "LEADSTATE-ABSENT"),
        (True, lb((neg, neg), (neg, neg), (neg, neg)), "LEADSTATE-ABSENT"),
        (True, lb((0.0, 0.0), (0.0, 0.0), (0.0, 0.0)), "LEADSTATE-ABSENT"),                    # a bound of exactly 0 is not above 0
    ]
    seen = set()
    for ok, l, want in cases:
        got = R.name_of(ok, l)
        assert got == want, (l, got, want)
        seen.add(got)
    assert seen == set(R.NAMES) and len(R.NAMES) == 5


def test_controls_ok_gate():
    assert R.controls_ok([0.01, -0.019], 0.02, True, True)
    assert not R.controls_ok([0.0, 0.03], 0.02, True, True)          # permuted labels read above 0.02
    assert R.controls_ok([-0.05, -0.3], 0.02, True, True, [-0.01])   # AM1: over-fit reads negative and is not a leak
    assert not R.controls_ok([0.0], 0.02, True, True, [-0.1, 0.01])  # AM1: permuted contrast separated above 0
    assert R.PRIMARY == "far"
    assert not R.controls_ok([0.0], -0.01, True, True)               # E1 raw tokens not above E0 at 30 to 60 m
    assert not R.controls_ok([0.0], 0.02, False, True)               # checkpoint sha
    assert not R.controls_ok([0.0], 0.02, True, False)               # E0 cache changed


# ------------------------------------------------------------------------------------------ instrument identities
@need_states
def test_labels_align_and_rows():
    fr = frame()
    assert fr.nc == 141 and len(fr.ci) == 14237
    m = fr.mask("main"); far = fr.mask("far")
    assert 1000 < m.sum() < 4000 and 0 < far.sum() < m.sum()
    assert (fr.gap[m] >= 0).all() and (fr.gap[m] <= 60).all() and (fr.gap[far] >= 30).all()
    assert fr.t[m].min() >= 10


@need_states
def test_dr2_equals_wua_a1_r2_stats_and_contrast_identity():
    import wua_a1 as A1
    fr = frame(); st = states(0)
    m = fr.mask("main")
    s, n = R.read_state(fr, st["L2"].astype(np.float64), fr.gap, m)
    mine = R.dr2(s, fr.W)
    ci, fo = fr.ci[m], fr.fo[m]
    pf = A1.oof_ridge(np.concatenate([st["L2"].astype(np.float64)[m], fr.ego[m]], 1), fr.gap[m], ci, fo); pe = A1.oof_ridge(fr.ego[m], fr.gap[m], ci, fo)
    ref = A1.r2_stats(fr.gap[m], pf, pe, ci, fr.W)
    assert abs(mine["dr2"] - ref["delta"]) < 1e-9 and np.allclose(mine["ci"], ref["ci"])
    c = R.contrast(s, s, fr.W)
    assert c["contrast"] == 0.0 and c["ci"] == [0.0, 0.0]


@need_states
def test_ctlr_real_reads_run_and_permuted_control_has_no_positive_leak():
    fr = frame(); st = states(0)
    cells, n = R.read_all(fr, R.stage_states(st))
    summ = R.summarize(cells, n, fr.W)
    for s in R.STAGES:
        for k in ("main", "far", "closing", "perm"):
            assert np.isfinite(summ[f"{k}|{s}"]["dr2"])
        # one-sided: no positive leak. The card's |dR2| <= 0.02 is NOT met by this reader on the card grid (permuted labels read about -0.2 to -0.3, as ADD155's own c1 control did: -0.25 on L1); see HANDOFF
        assert summ[f"perm|{s}"]["dr2"] <= R.PERM_ABS, (s, summ[f"perm|{s}"])


# ------------------------------------------------------------------------------------------ planted worlds: the reader must name the right stage
def _pair_lbs(plants):
    """INT = CTLr states with the gap written into the stages in `plants` (both bases); CTLr = unplanted."""
    fr = frame(); ints, ctls = {}, {}
    for b, base in ((0, "s0"), (1, "s1")):
        st = states(b); ctls[base] = {s: st[s] for s in R.STAGES}
        o = dict(st)
        for p in plants:
            o = R.plant(o, p, fr, seed=5 + b)
        ints[base] = {s: o[s] for s in R.STAGES}
    return R.lower_bounds_vs(fr, ints, ctls)


@need_states
@pytest.mark.parametrize("plants,want", [(("L2",), "LEADSTATE-REACHES"), (("L1",), "LEADSTATE-STOPS-AT-L1"), (("TOK",), "LEADSTATE-STOPS-AT-TOKENS"), (("L1", "L2"), "LEADSTATE-REACHES")])
def test_planted_gap_in_one_stage_is_named_right(plants, want):
    l = _pair_lbs(plants)
    assert R.name_of(True, l) == want, l
    for s in R.STAGES:                                # the planted stage reads above 0 on both bases, the others do not
        for b in ("s0", "s1"):
            assert (l[s][b] > 0) == (s in plants), (s, b, l[s][b])


@need_states
def test_nothing_planted_reads_absent_and_failed_control_reads_invalid():
    fr = frame()
    ints, ctls = {}, {}
    for b, base in ((0, "s0"), (1, "s1")):
        st = states(b); ctls[base] = {s: st[s] for s in R.STAGES}
        rng = np.random.default_rng(40 + b)
        ints[base] = {s: (st[s] + 0.05 * st[s].std(0) * rng.normal(size=st[s].shape)).astype(np.float32) for s in R.STAGES}       # noise only, no gap
    l = R.lower_bounds_vs(fr, ints, ctls)
    assert R.name_of(True, l) == "LEADSTATE-ABSENT", l
    pl = _pair_lbs(("L2",))
    assert R.name_of(False, pl) == "LEADSTATE-INVALID"


@need_states
def test_planted_state_keeps_permuted_control_at_or_below_zero():
    """The permuted-label control must stay near 0 on a planted state (the plant follows the TRUE gap, not the permuted one)."""
    fr = frame(); st = R.plant(states(0), "L1", fr)
    gp = fr.permuted_gap()
    m = np.isfinite(fr.ego).all(1) & np.isfinite(gp) & (gp >= 0) & (gp <= 60)
    s, _ = R.read_state(fr, st["L1"].astype(np.float64), gp, m)
    assert R.dr2(s, fr.W)["dr2"] <= R.PERM_ABS
    s2, _ = R.read_state(fr, st["L1"].astype(np.float64), fr.gap, fr.mask("main"))
    assert R.dr2(s2, fr.W)["dr2"] > 0.2


@need_states
def test_joint_change_reader_known_answer_passes_on_a_linear_world_and_fails_on_noise():
    fr = frame(); st = dict(states(0)); n = len(fr.ci)
    rng = np.random.default_rng(3)
    g = np.where(np.isfinite(fr.gap), fr.gap, 0.0); v = st["v"].astype(np.float64)
    u1, u2 = rng.normal(size=16), rng.normal(size=16)
    lin = np.outer(g, u1) + np.outer(v, u2) + 0.01 * rng.normal(size=(n, 16))
    good = R.joint_known_answer(fr, dict(st, L1=lin, L2=lin, L3=lin))
    assert all(good[l]["known_answer_pass"] for l in ("L1", "L2", "L3")), good
    bad = R.joint_known_answer(fr, dict(st, L1=rng.normal(size=(n, 16)), L2=rng.normal(size=(n, 16)), L3=rng.normal(size=(n, 16))))
    assert not any(bad[l]["known_answer_pass"] for l in ("L1", "L2", "L3")), bad


# ------------------------------------------------------------------------------------------ INT guard and checkpoints
def test_int_read_refuses_without_the_e1_manifest(tmp_path):
    assert R.cmd_read_int(str(tmp_path)) == 3
    (tmp_path / "A189_E1_TOKENS.json").write_text(json.dumps({"arm": "E0", "n_ok": 141}))
    assert R.cmd_read_int(str(tmp_path)) == 3


def test_extract_int_needs_tokens_dir_and_ctlr_refuses_one():
    assert R.main(["--extract", "INT_s0"]) == 3
    assert R.main(["--extract", "CTLr_s0", "--tokens-dir", "x"]) == 3


def test_banked_checkpoint_shas_and_strict_load():
    import hashlib
    for arm, want in R.BANKED_SHA.items():
        h = hashlib.sha256(open(f"{R.EXPORTS}/{arm}/ckpt_cfgstripped.pt", "rb").read()).hexdigest()
        assert h == want
    m, sha = R.load_model("CTLr_s0")                      # strict load with the class of diag188.py
    assert sha == R.BANKED_SHA["CTLr_s0"] and m.wm is not None


# ------------------------------------------------------------------------------------------ box-2 re-encode script with stand-in encoder modules
def _fake_modules(monkeypatch, tmp_path):
    import types, torch
    T = 5

    class E:
        @staticmethod
        def n_cache_frames(o):
            return o["n"]

        @staticmethod
        def decode_cache_frames(o, idx):
            return torch.arange(len(idx)).float()[:, None]

    core = types.ModuleType("encdist_core"); core.E = E; core.build_encoder = lambda seed, dev, quantize=False: types.SimpleNamespace(eval=lambda: None)
    re_ = types.ModuleType("encdist_reencode"); re_.load_lora = lambda enc, p: None
    def rows_(enc, fn, c, idx, pool, lenfn):
        n = lenfn.length(c)
        base = torch.load(str(tmp_path / "src" / "eval" / "clips" / f"{c}.pt"), weights_only=True)["pool4x10"].float()
        return (base[:n] * 1.1).to(torch.float8_e4m3fn) if n == base.shape[0] else (base[:n] * 1.1).to(torch.float8_e4m3fn)
    re_.encode_clip_rows = rows_
    r4 = types.ModuleType("encdist_reencode4"); r4.make_pool = lambda x: None
    for k, m in (("encdist_core", core), ("encdist_reencode", re_), ("encdist_reencode4", r4)):
        monkeypatch.setitem(sys.modules, k, m)


def _fake_world(tmp_path):
    import torch
    (tmp_path / "src" / "eval" / "clips").mkdir(parents=True); (tmp_path / "v2ep").mkdir()
    rows = []
    for i in range(3):
        c = f"clip{i}"; n = 4 + i
        torch.save({"pool4x10": torch.randn(n, 40, 8).to(torch.float8_e4m3fn), "v": torch.zeros(n)}, tmp_path / "src" / "eval" / "clips" / f"{c}.pt")
        torch.save({"n": n}, tmp_path / "v2ep" / f"{c}.v2ep.pt"); rows.append({"clip": c, "n_frames": n})
    (tmp_path / "src" / "eval" / "manifest.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    lora = tmp_path / "lora.pt"; lora.write_bytes(b"lora-bytes")
    import hashlib
    return str(lora), hashlib.sha256(b"lora-bytes").hexdigest()


def test_reencode_script_writes_slim_clips_resumes_and_drop_frame_fails(monkeypatch, tmp_path):
    import torch
    _fake_modules(monkeypatch, tmp_path); lora, sha = _fake_world(tmp_path)
    import a189_eval_reencode as S
    importlib.reload(S)
    base = ["--lora", lora, "--lora-sha256", sha, "--src-cache", str(tmp_path / "src"), "--v2ep-dir", str(tmp_path / "v2ep"), "--device", "cpu"]
    out = str(tmp_path / "out")
    assert S.main(base + ["--out", out]) == 0
    d = json.load(open(out + "/A189_E1_TOKENS.json"))
    assert d["n_ok"] == 3 and not d["fails"] and d["lora_sha256"] == sha and d["rel_l2_vs_source"] > 0
    f = torch.load(out + "/clip1.pt", weights_only=True)
    assert set(f) == {"clip", "pool4x10"} and f["pool4x10"].dtype == torch.float8_e4m3fn and tuple(f["pool4x10"].shape) == (5, 40, 8)
    os.remove(out + "/clip0.pt")
    assert S.main(base + ["--out", out]) == 0 and os.path.isfile(out + "/clip0.pt")                       # resume rebuilds the missing clip
    out2 = str(tmp_path / "out2")
    assert S.main(base + ["--out", out2, "--drop-frame", "clip1:1"]) == 2                                   # deliberate regression: the clip fails
    assert [x["clip"] for x in json.load(open(out2 + "/A189_E1_TOKENS.json"))["fails"]] == ["clip1"]
    assert S.main(["--lora", lora, "--lora-sha256", "0" * 64, "--src-cache", str(tmp_path / "src"), "--out", str(tmp_path / "o3")]) == 3     # wrong LoRA sha


def test_job_preflight_flags_each_problem(monkeypatch, tmp_path):
    import b2_a189_job as J
    monkeypatch.setattr(J, "B2", str(tmp_path).replace("\\", "/")); monkeypatch.setattr(J, "ROOT", str(tmp_path).replace("\\", "/") + "/a189")
    monkeypatch.setattr(J, "LORA", str(tmp_path / "none.pt")); monkeypatch.setattr(J, "SRC", str(tmp_path / "s")); monkeypatch.setattr(J, "V2EP", str(tmp_path / "v"))
    monkeypatch.setattr(J, "BUSY", str(tmp_path / "busy.txt")); monkeypatch.setattr(J, "gpu_used_mib", lambda: 5000)
    pr = J.problems()
    for want in ("LoRA file missing", "source cache clips missing", "v2ep frames missing", "GPU holds 5000 MiB > 3000"):
        assert want in pr, pr
    (tmp_path / "busy.txt").write_text("another owner")
    assert "box-2 busy file held by another owner" in J.problems(check_gpu=False)
    monkeypatch.setattr(J, "gpu_used_mib", lambda: None)
    assert "GPU memory not readable" in J.problems()
    assert J.main(["--preflight"]) == 3


# ------------------------------------------------------------------------------------------ pull verification
def test_verify_pull_accepts_a_good_folder_and_rejects_bad_ones(tmp_path):
    import torch, hashlib
    import verify_pull_a189 as V
    e0 = tmp_path / "e0"; (e0 / "clips").mkdir(parents=True); fol = tmp_path / "tok"; fol.mkdir()
    rows, files = [], {}
    for i in range(2):
        c = f"c{i}"; x = torch.randn(6, 40, 16).to(torch.float8_e4m3fn)
        torch.save({"pool4x10": x}, e0 / "clips" / f"{c}.pt"); rows.append({"clip": c})
        y = (x.float() * 1.4 + 0.3).to(torch.float8_e4m3fn); torch.save({"clip": c, "pool4x10": y}, fol / f"{c}.pt")
        p = str(fol / f"{c}.pt"); files[c] = {"md5": V.md5(p), "bytes": os.path.getsize(p)}
    (e0 / "manifest.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    (fol / "A189_E1_TOKENS.json").write_text(json.dumps({"lora_sha256": V.LORA_SHA, "n_ok": 2, "n_rows": 2, "fails": [], "files": files}))
    assert V.verify(str(fol), str(e0), n_expected=2)["ok"]
    # an E0 copy (distance 0) is not E1
    torch.save({"clip": "c0", "pool4x10": torch.load(e0 / "clips" / "c0.pt", weights_only=True)["pool4x10"]}, fol / "c0.pt")
    assert not V.verify(str(fol), str(e0), n_expected=2)["ok"]
    (fol / "c1.pt").write_bytes(b"x")
    assert not V.verify(str(fol), str(e0), n_expected=2)["ok"]


# ------------------------------------------------------------------------------------------ files: syntax, endings, forbidden words, no address
FORBID = re.compile("|".join(["vo" + "id", "super" + "seded", "retr" + "acted", "form" + "erly", "corr" + "ection", "with" + "drawn", "no lo" + "nger", "closed" + " loop"]), re.I)


def _files():
    out = []
    for root, _, fs in os.walk(CODE):
        if "__pycache__" in root or "/.pytest" in root.replace("\\", "/"):
            continue
        out += [os.path.join(root, f) for f in fs if f.endswith((".py", ".sh", ".sftp", ".md"))]
    return out


def test_no_forbidden_words_no_address_lf_endings_nonempty():
    ip = re.compile(r"\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b")
    for f in _files():
        b = open(f, "rb").read()
        assert len(b) > 0, f
        t = b.decode("utf-8")
        assert not FORBID.search(t), (f, FORBID.search(t).group(0))
        assert not ip.search(t), f
        if f.endswith(".sh"):
            assert b"\r" not in b, f
        assert len(f.replace("\\", "/")) <= 200


GITBASH = "C:/Program Files/Git/usr/bin/bash.exe" if os.path.isfile("C:/Program Files/Git/usr/bin/bash.exe") else "bash"


def test_shell_scripts_parse():
    for f in ("drive_a189.sh", "pull_a189.sh", "ship_a189.sh"):
        r = subprocess.run([GITBASH, "-n", f"{CODE}/{f}"], capture_output=True, text=True, encoding="utf-8")
        assert r.returncode == 0, (f, r.stderr)


def test_drive_script_has_lock_turn_wait_and_gpu_guard():
    t = open(f"{CODE}/drive_a189.sh", encoding="utf-8").read()
    for need in ("BOX2_BUSY.txt", "set -C", "A189_WAIT_H", "memory.used", "--preflight", "launch.ps1", "trap 'rm -f $M' EXIT"):
        assert need in t, need


def test_pull_script_deletes_only_after_verify_and_by_literal_path():
    t = open(f"{CODE}/pull_a189.sh", encoding="utf-8").read()
    assert t.index("verify_pull_a189.py") < t.index("Remove-Item") and t.index("MISMATCH") < t.index("Remove-Item")
    assert "D:\\\\tanitad\\\\a189\\\\out\\\\eval_E1_s0" in t and "DELETIONS_A189.log" in t


def test_ship_plan_lists_two_files_with_sha():
    r = subprocess.run([sys.executable, f"{CODE}/ship_a189.py", "--list"], capture_output=True, text=True, encoding="utf-8")
    d = json.loads(r.stdout)
    assert sorted(d) == ["code/a189_eval_reencode.py", "code/b2_a189_job.py"] and all(len(v) == 64 for v in d.values())
