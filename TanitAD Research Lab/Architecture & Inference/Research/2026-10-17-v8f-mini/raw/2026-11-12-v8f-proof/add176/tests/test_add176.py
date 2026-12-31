"""Tests of the ADD176 build (card PREREG_V8F_PROOF_ADD176.md, sha256 61398d31...). CPU only, tiny stand-in encoder, synthetic zips and caches.
Every control has a deliberate-regression arm that must read RED. Run: C:/Users/Admin/venvs/tanitad/Scripts/python.exe -m pytest tests -q --basetemp=C:/Users/Admin/.../bt"""
import hashlib, io, json, os, sys, zipfile
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__))).replace("\\", "/")
ENC = (HERE + "/encdist") if os.path.isdir(HERE + "/encdist") else os.path.abspath(HERE + "/../encdist").replace("\\", "/")
os.environ["ADD176_ENCDIST"] = ENC
for p in (HERE, ENC):
    if p not in sys.path:
        sys.path.insert(0, p)
import numpy as np
import pandas as pd
import pytest
import torch

import add176_core as K
import add176_gate as G
import add176_finish as FIN
import add176_c5 as C5
import add176_argv as AV
import add176_stage as S
import add176_run as RUN
import add176_project as PRJ

FIX = HERE + "/tests/fixtures"


# ------------------------------------------------------------------------------------------------ synthetic caches
def _clip_dict(seed, n=5, d=8):
    g = torch.Generator().manual_seed(seed)
    return {"pool4x10": torch.randn(n, 40, d, generator=g).to(torch.float8_e4m3fn), "mean": torch.randn(n, d, generator=g).to(torch.float16), "v": torch.randn(n, generator=g),
            "a": torch.randn(n, generator=g), "steer": torch.randn(n, generator=g), "yaw_rate": torch.randn(n, generator=g), "kin3": torch.randn(n, 3, generator=g)}


def make_union(root, n_clips=6, part_split=3):
    os.makedirs(f"{root}/train/clips", exist_ok=True)
    rows = []
    for i in range(n_clips):
        c = f"clip{i:02d}"
        p = f"{root}/train/clips/{c}.pt"
        torch.save(_clip_dict(i), p)
        rows.append({"clip": c, "n_frames": 5, "file": f"clips/{c}.pt", "bytes": os.path.getsize(p), "md5": K.md5_file(p), "grids": ["4x10"], "shapes": {"pool4x10": [5, 40, 8]},
                     "repack": {"part": "corpus" if i < part_split else "10k"}})
    with open(f"{root}/train/manifest.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    json.dump({"n_clips": n_clips}, open(f"{root}/train/meta.json", "w"))
    return rows


def write_all_int(union, int_cache, rows, scale=1.0):
    ledger = f"{int_cache}/ledger.jsonl"
    os.makedirs(int_cache, exist_ok=True)
    with open(ledger, "w") as lf:
        for r in rows:
            c = r["clip"]
            new = (K.load_clip(f"{union}/train/clips/{c}.pt")["pool4x10"].float() * scale + 0.5).to(torch.float8_e4m3fn)
            w = K.write_int_clip(f"{union}/train/clips/{c}.pt", f"{int_cache}/train/clips/{c}.pt", new)
            lf.write(json.dumps({"clip": c, "status": "OK", "int_file": {"md5": w["md5"], "bytes": w["bytes"]}}) + "\n")
    return ledger


@pytest.fixture
def world(tmp_path):
    union = str(tmp_path / "union").replace("\\", "/"); ic = str(tmp_path / "int").replace("\\", "/")
    rows = make_union(union)
    ledger = write_all_int(union, ic, rows)
    lora = str(tmp_path / "lora.pt"); open(lora, "wb").write(b"lora")
    fin = FIN.build(ic, union, "E1_s0", lora, [ledger])
    return {"union": union, "int": ic, "rows": rows, "ledger": ledger, "lora": lora, "fin": fin, "tmp": tmp_path}


# ------------------------------------------------------------------------------------------------ planning
def test_sample_and_blocks_are_pure_and_cover(world):
    rows = world["rows"]
    a = K.sample_clips(rows, "corpus", 2); b = K.sample_clips(list(reversed(rows)), "corpus", 2)
    assert a == b and len(a) == 2 and all(c in {r["clip"] for r in rows if r["repack"]["part"] == "corpus"} for c in a)
    clips = [f"c{i:03d}" for i in range(650)]
    ch = {c: int(c[1:]) // 7 for c in clips}
    bl = K.plan_blocks(clips, 300, key=lambda c: ch[c])
    assert [len(x) for x in bl] == [300, 300, 50] and sorted(sum(bl, [])) == clips and bl == K.plan_blocks(list(reversed(clips)), 300, key=lambda c: ch[c])
    assert all(len({ch[c] for c in b}) <= 300 // 7 + 2 for b in bl)                       # clips of one chunk sit together
    assert max(len(x) for x in K.plan_blocks(clips, 300)) <= 300


# ------------------------------------------------------------------------------------------------ INT clip + c5
def test_int_clip_replaces_only_pool_and_c5_passes(world):
    r = C5.run(world["union"], world["int"])
    assert r["PASS"] and r["n"] == 6 and not r["failed"] and not r["md5_mismatch"] and r["manifest"]["ok"] and r["pool_unchanged"] == []


def test_make_int_clip_refuses_wrong_dtype_or_shape(world):
    src = K.load_clip(f"{world['union']}/train/clips/clip00.pt")
    with pytest.raises(ValueError):
        K.make_int_clip(src, src["pool4x10"].float())
    with pytest.raises(ValueError):
        K.make_int_clip(src, src["pool4x10"][:, :20])


@pytest.mark.parametrize("mutant", ["other_field", "drop_key", "pool_dtype", "extra_key"])
def test_c5_regression_arms_read_red(world, mutant):
    dst = f"{world['int']}/train/clips/clip02.pt"
    d = K.load_clip(dst)
    if mutant == "other_field":
        d["v"] = d["v"] + 1e-3
    elif mutant == "drop_key":
        del d["kin3"]
    elif mutant == "pool_dtype":
        d["pool4x10"] = d["pool4x10"].to(torch.float16)
    else:
        d["extra"] = torch.zeros(1)
    torch.save(d, dst)
    assert not K.c5_check_clip(f"{world['union']}/train/clips/clip02.pt", dst)["ok"]
    assert not C5.run(world["union"], world["int"])["PASS"]


def test_c5_md5_of_manifest_row_is_checked(world):
    rows = K.read_manifest(f"{world['int']}/train/manifest.jsonl")
    rows[1]["md5"] = "0" * 32
    open(f"{world['int']}/train/manifest.jsonl", "w").write("".join(json.dumps(r) + "\n" for r in rows))
    r = C5.run(world["union"], world["int"])
    assert not r["PASS"] and r["md5_mismatch"] == [rows[1]["clip"]]


def test_c5_detects_an_unchanged_pool(world):
    """E0 written as INT would leave pool4x10 identical: reported (information), and c5 itself still passes (the lever is not c5's question)."""
    ic = str(world["tmp"] / "int_e0")
    rows = world["rows"]
    ledger = f"{ic}/l.jsonl"; os.makedirs(ic)
    with open(ledger, "w") as lf:
        for r in rows:
            c = r["clip"]; w = K.write_int_clip(f"{world['union']}/train/clips/{c}.pt", f"{ic}/train/clips/{c}.pt", K.load_clip(f"{world['union']}/train/clips/{c}.pt")["pool4x10"])
            lf.write(json.dumps({"clip": c, "status": "OK", "int_file": {"md5": w["md5"], "bytes": w["bytes"]}}) + "\n")
    FIN.build(ic, world["union"], "E0", None, [ledger])
    r = C5.run(world["union"], ic)
    assert r["PASS"] and len(r["pool_unchanged"]) == 6


# ------------------------------------------------------------------------------------------------ manifest
def test_int_manifest_changes_only_md5_bytes_int_and_keeps_order(world):
    a = K.read_manifest(f"{world['union']}/train/manifest.jsonl"); b = K.read_manifest(f"{world['int']}/train/manifest.jsonl")
    assert [r["clip"] for r in a] == [r["clip"] for r in b]
    for x, y in zip(a, b):
        assert {k for k in set(x) | set(y) if x.get(k) != y.get(k)} == {"md5", "bytes", "int"} or {k for k in set(x) | set(y) if x.get(k) != y.get(k)} <= {"md5", "bytes", "int"}
        assert y["int"]["src_md5"] == x["md5"] and y["md5"] != x["md5"]
    assert K.sha256_file(f"{world['int']}/train/manifest.jsonl") != K.sha256_file(f"{world['union']}/train/manifest.jsonl")


@pytest.mark.parametrize("mutant", ["reorder", "n_frames", "drop_clip"])
def test_manifest_check_regression_arms_read_red(world, mutant):
    p = f"{world['int']}/train/manifest.jsonl"
    rows = K.read_manifest(p)
    if mutant == "reorder":
        rows[0], rows[1] = rows[1], rows[0]
    elif mutant == "n_frames":
        rows[2]["n_frames"] = 6
    else:
        rows = rows[:-1]
    open(p, "w").write("".join(json.dumps(r) + "\n" for r in rows))
    assert not K.c5_manifest_check(f"{world['union']}/train/manifest.jsonl", p)["ok"]


def test_finish_requires_every_clip_unless_hybrid(world, monkeypatch):
    import shutil
    monkeypatch.setattr(os, "symlink", lambda src, dst: shutil.copyfile(src, dst))            # the dev box has no symlink right; the pod does
    ic2 = str(world["tmp"] / "int2"); os.makedirs(ic2)
    half = [json.loads(x) for x in open(world["ledger"])][:2]
    lg = f"{ic2}/l.jsonl"
    open(lg, "w").write("".join(json.dumps(x) + "\n" for x in half))
    for x in half:
        os.makedirs(f"{ic2}/train/clips", exist_ok=True)
        os.replace(f"{world['int']}/train/clips/{x['clip']}.pt", f"{ic2}/train/clips/{x['clip']}.pt")
    with pytest.raises(KeyError):
        FIN.build(ic2, world["union"], "E1_s0", world["lora"], [lg])
    r = FIN.build(ic2, world["union"], "E1_s0", world["lora"], [lg], hybrid=True)
    assert r["n_replaced"] == 2 and r["hybrid"]
    assert sum(os.path.exists(f"{ic2}/train/clips/clip{i:02d}.pt") for i in range(6)) == 6


# ------------------------------------------------------------------------------------------------ c1 / c1b comparison
def test_agg_reads_exact_zero_for_equal_and_flags_one_flipped_value():
    x = torch.randn(4, 40, 8).to(torch.float8_e4m3fn)
    a = K.Agg(); a.add(x, x.clone())
    s = a.stats()
    assert s["exact"] and s["max_abs"] == 0.0 and s["unequal_fraction"] == 0.0 and s["clips_unequal"] == 0         # the zero control
    y = x.clone().float(); y[2, 5, 3] += 0.5
    b = K.Agg(); b.add(y.to(torch.float8_e4m3fn), x)
    sb = b.stats()
    assert not sb["exact"] and sb["max_abs"] > 0 and 0 < sb["unequal_fraction"] < 0.01 and sb["clips_unequal"] == 1


def test_c1_verdict_stops_when_any_source_is_not_exact():
    ok = {"exact": True, "max_abs": 0.0}; bad = {"exact": False, "max_abs": 0.25, "unequal_fraction": 0.03}
    assert K.c1_verdict({"corpus": ok, "10k": ok})["PASS"]
    v = K.c1_verdict({"corpus": ok, "10k": bad})
    assert not v["PASS"] and v["stop_before_gpu_stage"] and v["per_source"]["10k"]["unequal_fraction"] == 0.03
    assert not K.c1_verdict({})["PASS"]


# ------------------------------------------------------------------------------------------------ argv
@pytest.mark.parametrize("name,b", [("CTL_s0", 0), ("CTL_s1", 1)])
def test_int_argv_differs_from_ctl_only_in_cache_dir_and_out(name, b):
    ctl = json.load(open(f"{FIX}/{name}.argv.json"))
    d = AV.render(f"{FIX}/{name}.argv.json", b, "/workspace/v8proof/add176/cache_int", "/workspace/v8proof/add176/run")
    t, n = ctl["argv"], d["argv"]
    assert len(t) == len(n) and d["run"] == f"INT_s{b}"
    diff = [i for i in range(len(t)) if t[i] != n[i]]                                    # an independent diff, not the function's own assert
    assert sorted(t[i - 1] for i in diff) == ["--cache-dir", "--out"] and n[t.index("--cache-dir") + 1] == "/workspace/v8proof/add176/cache_int"
    for flag in ("--init-ckpt", "--dagger-bank", "--dagger-bank-sha256", "--steps", "--lr", "--seed", "--dagger-p"):
        assert n[n.index(flag) + 1] == t[t.index(flag) + 1]


def test_int_argv_refuses_a_duplicated_flag_and_a_wrong_name():
    ctl = json.load(open(f"{FIX}/CTL_s0.argv.json"))
    ctl["argv"] = ctl["argv"] + ["--cache-dir", "/x"]
    with pytest.raises(ValueError):
        K.argv_for_int(ctl, "/a", "/b")
    with pytest.raises(AssertionError):
        AV.render(f"{FIX}/CTL_s0.argv.json", 1, "/a", "/b")                              # CTL_s0 rendered as INT_s1


# ------------------------------------------------------------------------------------------------ c2: the gate
def _selfcheck(path, ok=True):
    json.dump({"declared_vs_built": "PASS" if ok else "FAIL", "live": {"pass": ok}}, open(path, "w"))


def _gate_world(w):
    ctl = json.load(open(f"{FIX}/CTL_s0.argv.json"))
    run = K.argv_for_int(ctl, w["int"], str(w["tmp"] / "out"))
    ctl_run = {"run": "CTL_s0", "argv": ctl["argv"][:]}
    ctl_run["argv"][ctl_run["argv"].index("--cache-dir") + 1] = w["union"]
    sc = str(w["tmp"] / "selfcheck.json"); _selfcheck(sc)
    tree = {"stack/scripts/v8f_mini_train.py": "a" * 64}
    return run, ctl_run, sc, tree


def test_gate_mints_and_verifies_an_int_run(world, monkeypatch):
    monkeypatch.setattr(G, "CACHE_UNION", world["union"])
    run, _, sc, tree = _gate_world(world)
    tp = str(world["tmp"] / "PASS.json")
    tok = G.mint(run, sc, tree, tp, cache_union=world["union"])
    assert tok["manifest_sha256"] == world["fin"]["manifest_sha256"]
    assert G.verify(tp, run, tree, cache_union=world["union"]) == []


def test_c2_deliberate_regression_argv_pointed_at_cache_union_fails_on_the_manifest(world):
    run, ctl_run, sc, tree = _gate_world(world)
    tp = str(world["tmp"] / "PASS.json")
    G.mint(run, sc, tree, tp, cache_union=world["union"])
    pr = G.verify(tp, ctl_run | {"run": "INT_s0"}, tree, cache_union=world["union"])      # the INT token, the argv of the control's cache
    assert any(p.startswith("MANIFEST") for p in pr) and any("argv sha256" in p for p in pr)
    with pytest.raises(ValueError):                                                       # and a token cannot be minted for cache_union's manifest
        G.mint(ctl_run, sc, tree, str(world["tmp"] / "P2.json"), cache_union=world["union"])


@pytest.mark.parametrize("mutant", ["tree", "selfcheck_changed", "selfcheck_fail", "missing_clip", "argv_token"])
def test_gate_regression_arms_read_red(world, mutant):
    run, _, sc, tree = _gate_world(world)
    tp = str(world["tmp"] / "PASS.json")
    G.mint(run, sc, tree, tp, cache_union=world["union"])
    now = dict(tree)
    if mutant == "tree":
        now["stack/scripts/v8f_mini_train.py"] = "b" * 64
    elif mutant == "selfcheck_changed":
        _selfcheck(sc, ok=True); open(sc, "a").write(" ")
    elif mutant == "selfcheck_fail":
        _selfcheck(sc, ok=False)
    elif mutant == "missing_clip":
        os.remove(f"{world['int']}/train/clips/clip03.pt")
    else:
        run = {"run": run["run"], "argv": run["argv"] + ["--extra", "1"]}
    assert G.verify(tp, run, now, cache_union=world["union"]) != []


def test_mint_refuses_a_failed_selfcheck(world):
    run, _, sc, tree = _gate_world(world)
    _selfcheck(sc, ok=False)
    with pytest.raises(ValueError):
        G.mint(run, sc, tree, str(world["tmp"] / "PASS.json"), cache_union=world["union"])


# ------------------------------------------------------------------------------------------------ stage (local zips as the remote)
def _png_free_remote(tmp, chunks):
    """chunk -> camera zip (members <clip>.camera_front_wide_120fov.mp4 / .timestamps.parquet), egomotion zip, intrinsics parquet."""
    rem = tmp / "remote"; rem.mkdir()
    for ch, clips in chunks.items():
        with zipfile.ZipFile(rem / f"cam{ch}.zip", "w") as z:
            for c in clips:
                if c.startswith("nocam"):
                    continue
                z.writestr(f"{c}.camera_front_wide_120fov.mp4", b"mp4-" + c.encode() * 50)
                z.writestr(f"{c}.camera_front_wide_120fov.timestamps.parquet", b"ts-" + c.encode())
        with zipfile.ZipFile(rem / f"ego{ch}.zip", "w") as z:
            for c in clips:
                z.writestr(f"{c}.egomotion.parquet", b"ego-" + c.encode())
        pd.DataFrame([dict(clip_id=c, camera_name="camera_front_wide_120fov", cx=1.0, cy=2.0, width=3.0, height=4.0, **{f"fw_poly_{k}": float(k) for k in range(5)}) for c in clips]).set_index("clip_id").to_parquet(rem / f"intr{ch}.parquet")

    def opener(path):
        import re
        ch = int(re.search(r"chunk_(\d+)", path).group(1))
        name = "cam" if path.startswith("camera/") else ("ego" if path.startswith("labels/egomotion") else "intr")
        return open(rem / (f"{name}{ch}.zip" if name != "intr" else f"intr{ch}.parquet"), "rb")
    return opener


def test_stage_block_layout_and_ledger(tmp_path):
    chunks = {0: ["a0", "a1"], 7: ["b0"]}
    op = _png_free_remote(tmp_path, chunks)
    root = str(tmp_path / "stage")
    rows, wall, nbytes, nok = S.stage_block(["a0", "a1", "b0"], {"a0": 0, "a1": 0, "b0": 7}, root, op, threads=2, ledger=str(tmp_path / "led.jsonl"))
    assert nok == 3 and all(r["status"] == "OK" for r in rows) and nbytes > 0
    for c in ("a0", "a1", "b0"):
        assert os.path.getsize(f"{root}/r0/camera_front_wide/{c}.mp4") > 0 and os.path.exists(f"{root}/r0/camera_front_wide/{c}.timestamps.parquet")
    with zipfile.ZipFile(f"{root}/labels/egomotion/egomotion_all.zip") as z:
        assert sorted(z.namelist()) == ["a0.egomotion.parquet", "a1.egomotion.parquet", "b0.egomotion.parquet"] and z.read("b0.egomotion.parquet") == b"ego-b0"
        assert all(i.compress_type == zipfile.ZIP_STORED for i in z.infolist())
    ci = pd.read_csv(f"{root}/calibration/physicalai_front_wide_intrinsics.csv")
    assert list(ci.columns) == ["clip_id"] + S.ICOLS and sorted(ci.clip_id) == ["a0", "a1", "b0"]
    assert len(open(tmp_path / "led.jsonl").read().splitlines()) == 3


def test_stage_reports_a_missing_camera_member_as_a_failure(tmp_path):
    op = _png_free_remote(tmp_path, {0: ["a0", "nocam1"]})
    rows, _, _, nok = S.stage_block(["a0", "nocam1"], {"a0": 0, "nocam1": 0}, str(tmp_path / "stage"), op, threads=1)
    assert nok == 1 and [r["status"] for r in rows if r["clip"] == "nocam1"] == ["FAIL"]
    with zipfile.ZipFile(tmp_path / "stage/labels/egomotion/egomotion_all.zip") as z:
        assert z.namelist() == ["a0.egomotion.parquet"]


# ------------------------------------------------------------------------------------------------ deletion safety
def test_delete_block_stays_inside_its_work_folder_and_logs(tmp_path, monkeypatch):
    add = str(tmp_path / "add").replace("\\", "/")
    monkeypatch.setattr(RUN, "ADD", add); monkeypatch.setattr(RUN, "DELETIONS", str(tmp_path / "DEL.log"))
    blk = f"{add}/work/t/block_0000"
    os.makedirs(blk + "/stage"); open(blk + "/stage/x", "wb").write(b"1234567")
    assert RUN.delete_block("t", blk) == 7 and not os.path.exists(blk)
    line = open(tmp_path / "DEL.log").read()
    assert blk in line and "7 B" in line
    keep = f"{add}/cache_int"; os.makedirs(keep); open(keep + "/f", "w").write("x")
    for bad in (keep, f"{add}/work/t/", f"{add}/work/t/../../cache_int", "relative/path", f"{add}/work/other/block_0000"):
        with pytest.raises(AssertionError):
            RUN.delete_block("t", bad)
    assert os.path.exists(keep + "/f")


# ------------------------------------------------------------------------------------------------ the encode glue (tiny stand-in encoder)
def _v2ep(path, n):
    import torchvision
    fr = [torchvision.io.encode_png(torch.randint(0, 255, (3, 256, 640), dtype=torch.uint8), compression_level=1) for _ in range(2 * n)]
    torch.save({"jpeg_buf": torch.cat(fr), "jpeg_len": torch.tensor([len(x) for x in fr]), "codec": "png"}, path)


class _Probe:
    """Wraps an encoder and records the batch sizes it is called with."""

    def __init__(self, enc):
        self.enc, self.sizes = enc, []
        self.backbone = enc.backbone

    def field(self, g):
        self.sizes.append(int(g.shape[0]))
        return self.enc.field(g)

    def eval(self):
        return self


def test_encode_glue_writes_int_clips_reads_c1_zero_on_a_matching_cache_and_red_on_a_mutant(tmp_path, monkeypatch):
    import encdist_core as C
    import encdist_reencode4 as R4
    import add176_encode as EN
    n = 11
    enc = C.tiny_encoder(seed=0, blocks=2)
    probe = _Probe(enc)
    v2 = tmp_path / "v2ep"; v2.mkdir()
    union = tmp_path / "union"; (union / "train/clips").mkdir(parents=True)
    rows = []
    pool = R4.make_pool(False)
    import encdist_reencode as RE
    for j, part in enumerate(("corpus", "10k")):
        c = f"cl{j}"
        _v2ep(str(v2 / f"{c}.v2ep.pt"), n)
        import encdist_core as C2
        o = torch.load(str(v2 / f"{c}.v2ep.pt"), weights_only=False)
        fr = C2.E.decode_cache_frames(o, list(range(n)))
        ref = RE.encode_clip_rows(enc, lambda cl, st, fr=fr: fr[st], c, list(range(n)), pool, EN.LenFn(n))       # the cache the control must reproduce
        d = {"pool4x10": ref, "v": torch.arange(n, dtype=torch.float32)}
        torch.save(d, union / f"train/clips/{c}.pt")
        rows.append({"clip": c, "n_frames": n, "file": f"clips/{c}.pt", "bytes": 1, "md5": K.md5_file(str(union / f"train/clips/{c}.pt")), "repack": {"part": part}})
    man = tmp_path / "manifest.jsonl"; man.write_text("".join(json.dumps(r) + "\n" for r in rows))
    open(tmp_path / "clips.txt", "w").write("cl0\ncl1\n")
    monkeypatch.setattr(C, "build_encoder", lambda *a, **k: probe)

    def run(mode, tag):
        return EN.main(["--clips", str(tmp_path / "clips.txt"), "--v2ep", str(v2), "--cache-union", str(union / "train/clips"), "--manifest", str(man), "--encoder", "E0", "--mode", mode,
                        "--int-cache", str(tmp_path / f"int_{tag}"), "--ledger", str(tmp_path / f"led_{tag}.jsonl"), "--result", str(tmp_path / f"res_{tag}.json"), "--prio", str(tmp_path / "NOPRIO"),
                        "--device", "cpu"])
    assert run("c1", "a") == 0
    res = json.load(open(tmp_path / "res_a.json"))
    assert res["c1_by_part"]["corpus"]["exact"] and res["c1_by_part"]["10k"]["exact"] and res["c1_by_part"]["corpus"]["max_abs"] == 0.0     # the control reads its known value
    assert not os.path.exists(tmp_path / "int_a")                                        # mode c1 writes nothing
    assert max(probe.sizes) == 8 and probe.sizes.count(3) >= 2                           # n = 11: batches 8 + a TRUE-size 3 (FIX-I0), not a padded 8
    assert run("int", "b") == 0
    w = K.load_clip(str(tmp_path / "int_b/train/clips/cl0.pt"))
    assert set(w) == {"pool4x10", "v"} and torch.equal(w["v"], torch.arange(n, dtype=torch.float32))
    # regression: a mutant encoder (its field scaled) must make c1 read NOT exact
    mut = _Probe(enc)
    orig = mut.field
    mut.field = lambda g: orig(g) * 1.07
    monkeypatch.setattr(C, "build_encoder", lambda *a, **k: mut)
    assert run("c1", "c") == 0
    rc = json.load(open(tmp_path / "res_c.json"))["c1_by_part"]
    assert not rc["corpus"]["exact"] and rc["corpus"]["max_abs"] > 0 and rc["corpus"]["unequal_fraction"] > 0
    # resume: a rerun skips clips already OK in the ledger
    n_before = len(open(tmp_path / "led_b.jsonl").read().splitlines())
    assert run("int", "b") == 0 and len(open(tmp_path / "led_b.jsonl").read().splitlines()) == n_before
    # PRIORITY_refcv9 present: exits 75 before the first clip
    (tmp_path / "PRIO").write_text("x")
    assert EN.main(["--clips", str(tmp_path / "clips.txt"), "--v2ep", str(v2), "--cache-union", str(union / "train/clips"), "--manifest", str(man), "--encoder", "E0", "--mode", "c1",
                    "--ledger", str(tmp_path / "led_d.jsonl"), "--result", str(tmp_path / "res_d.json"), "--prio", str(tmp_path / "PRIO"), "--device", "cpu"]) == 75


def test_encode_without_the_episode_length_would_pad_the_final_batch():
    """The regression arm of the true-size batch: a cache_fn without ``length`` encodes the last 3 frames as a padded batch of 8 (the FIX-I0 defect)."""
    import encdist_core as C
    import encdist_reencode as RE
    import encdist_reencode4 as R4
    import add176_encode as EN
    enc = _Probe(C.tiny_encoder(seed=0, blocks=2))
    fr = C.synthetic_frames(11, seed=1)
    RE.encode_clip_rows(enc, lambda c, st: fr[st], "c", list(range(11)), R4.make_pool(False), EN.LenFn(11))
    good = list(enc.sizes); enc.sizes.clear()
    RE.encode_clip_rows(enc, lambda c, st: fr[st], "c", list(range(11)), R4.make_pool(False), None)
    assert good == [8, 3] and enc.sizes == [8, 8]


# ------------------------------------------------------------------------------------------------ projection
def test_projection_is_the_arithmetic_of_the_smoke_rates():
    sm = {"clips": {"corpus": 50, "10k": 50}, "stage": {"bytes": 1_300_000_000, "MB_per_s": 26.0, "mp4_MB_mean": 12.6}, "build": {"clips_per_h": 200.0, "v2ep_MB_mean": 37.4},
          "encode_E0": {"fps": 40.0}, "encode_E1_s0": {"fps": 30.0, "gpu_held_s": 700.0, "encode_s": 336.7}}
    p = PRJ.project(sm, n=14512, train_s_per_step=0.34)
    assert p["download_GB"] == pytest.approx(14512 * 13 / 1000, abs=0.1)
    assert p["encode_gpu_h_E1_s0"] == pytest.approx(14512 * 101 / 30 / 3600, abs=0.01)
    assert p["build_wall_h_at_workers"] == pytest.approx(14512 / 200, abs=0.01) and p["build_cpu_process_h"] == pytest.approx(2 * 14512 / 200, abs=0.01)
    assert p["gpu_h_incl_per_block_load_overhead"] == pytest.approx(14512 * 101 / 30 / 3600 + 49 * (700 - 336.7) / 3600, abs=0.01)
    assert p["disk_GB_block_peak"] == pytest.approx(300 * (12.6 + 37.4) / 1000, abs=0.01) and p["disk_GB_int_cache"] == pytest.approx(63.2, abs=0.1)
    assert p["stop_gpu_h"] <= 40.0
    slow = PRJ.project(dict(sm, encode_E1_s0={"fps": 3.0, "gpu_held_s": 700.0, "encode_s": 336.7}), n=14512)
    assert slow["encode_gpu_h_E1_s0"] > 10 * p["encode_gpu_h_E1_s0"] * 0.99 and slow["stop_gpu_h"] == 40.0


# ------------------------------------------------------------------------------------------------ c1b
def test_c1b_file_sha_matches_the_reference_route_and_reads_red_for_a_mutant(tmp_path, monkeypatch):
    import encdist_core as C
    import encdist_reencode4 as R4
    import add176_c1b as C1B
    n = 11
    enc = C.tiny_encoder(seed=0, blocks=2)
    v2 = tmp_path / "v2ep"; v2.mkdir()
    for c in ("m0", "m1"):
        _v2ep(str(v2 / f"{c}.v2ep.pt"), n)
    np.savez(tmp_path / "sel.npz", MID_clips=np.array(["m0", "m1"]), MID_clip_idx=np.array([0, 0, 0, 1, 1]), MID_t=np.array([10 - 7, 9, 10, 2, 10]))
    monkeypatch.setattr(C, "build_encoder", lambda *a, **k: enc)
    run = lambda tag, *x: C1B.main(["--arm", "E0", "--sel", str(tmp_path / "sel.npz"), "--v2ep", str(v2), "--out", str(tmp_path / tag), "--bins", "MID", "--device", "cpu", *x])
    assert run("ref") == 1                                                      # no reference given: PASS is not claimed
    ref = json.load(open(tmp_path / "ref/c1b.json"))["bins"]["MID"]["f16_sha256"]
    a = np.load(tmp_path / "ref/DEP4_MID.f16"); assert a.dtype == np.float16 and a.shape == (5, 40, 16)
    assert run("again", "--ref-sha", f"MID={ref}") == 0                          # same route, same file: identical sha
    assert run("again2", "--ref-f16", f"MID={tmp_path / 'ref/DEP4_MID.f16'}") == 0
    mut = _Probe(enc); _orig = mut.field; mut.field = lambda g: _orig(g) * 1.07   # a different encoder function (B = 0 makes a new LoRA seed an identity): the control must go RED
    monkeypatch.setattr(C, "build_encoder", lambda *a, **k: mut)
    assert run("mut", "--ref-sha", f"MID={ref}") == 1
    r = json.load(open(tmp_path / "mut/c1b.json"))["bins"]["MID"]
    assert r["equals_reference_sha"] is False
    assert run("mut2", "--ref-f16", f"MID={tmp_path / 'ref/DEP4_MID.f16'}") == 1


# ================================================================================================ AM1: the CTLr arm and the full stage
import add176_full as FULLRUN


def _arm_world(world, scale_ctlr=0.9):
    """world['int'] holds the INT cache (E1_s0). Adds the CTLr cache (E0: other tokens) over the same union, finished with the E0 encoder. Returns the dict extended with 'ctlr'."""
    ic = str(world["tmp"] / "ctlr").replace("\\", "/")
    ledger = write_all_int(world["union"], ic, world["rows"], scale=scale_ctlr)
    fin = FIN.build(ic, world["union"], "E0", None, [ledger])
    return dict(world, ctlr=ic, ctlr_ledger=ledger, ctlr_fin=fin)


def _runs(w, b=0, tree=None):
    return {arm: AV.render(f"{FIX}/CTL_s{b}.argv.json", b, w[key], str(w["tmp"] / "out"), arm) for arm, key in (("INT", "int"), ("CTLr", "ctlr"))}


# ------------------------------------------------------------------------------------------------ argv for the two arms
@pytest.mark.parametrize("arm,b", [("INT", 0), ("CTLr", 0), ("INT", 1), ("CTLr", 1)])
def test_arm_argv_differs_from_ctl_only_in_cache_dir_and_out(arm, b):
    ctl = json.load(open(f"{FIX}/CTL_s{b}.argv.json"))
    d = AV.render(f"{FIX}/CTL_s{b}.argv.json", b, f"/c/{arm}", "/r", arm)
    t, n = ctl["argv"], d["argv"]
    assert d["run"] == f"{arm}_s{b}" and d["source"] == f"CTL_s{b}" and len(t) == len(n)
    diff = [i for i in range(len(t)) if t[i] != n[i]]
    assert sorted(t[i - 1] for i in diff) == ["--cache-dir", "--out"]                                  # an independent diff
    assert n[t.index("--out") + 1] == f"/r/{arm}_s{b}/train" and n[t.index("--cache-dir") + 1] == f"/c/{arm}"


def test_arm_argv_refuses_ctlb_unknown_arm_and_a_wrong_seed_name():
    with pytest.raises(ValueError):
        K.argv_for_arm(json.load(open(f"{FIX}/CTLb_s0.argv.json")), "/a", "/b", "CTLr")
    with pytest.raises(ValueError):
        K.argv_for_arm(json.load(open(f"{FIX}/CTL_s0.argv.json")), "/a", "/b", "CTL")
    with pytest.raises(AssertionError):
        AV.render(f"{FIX}/CTL_s0.argv.json", 1, "/a", "/b", "CTLr")


def test_run_order_is_the_cards():
    assert K.RUN_ORDER == ("INT_s0", "CTLr_s0", "INT_s1", "CTLr_s1")


# ------------------------------------------------------------------------------------------------ the plan
def test_plan_full_head_block_carries_smoke_and_c1b_and_covers_once():
    allc = [f"c{i:04d}" for i in range(1000)]
    ch = {c: int(c[1:]) // 9 for c in allc + ["x1", "x2"]}
    smoke = allc[100:150]
    c1b = allc[140:200] + ["x1", "x2"]                                                                 # 10 overlap the smoke, 2 are not training clips
    p = K.plan_full(allc, smoke, c1b, 300, key=lambda c: ch[c])
    assert set(p["head"]) == set(smoke) | set(allc[140:200]) and p["extra"] == ["x1", "x2"]
    flat = p["head"] + sum(p["rest"], [])
    assert sorted(flat) == allc and len(flat) == len(set(flat))                                        # every clip once
    assert max(len(b) for b in p["rest"]) <= 300 and p["rest"][0] != p["head"]
    q = K.plan_full(list(reversed(allc)), list(reversed(smoke)), list(reversed(c1b)), 300, key=lambda c: ch[c])
    assert q == p                                                                                      # a pure function of the sets
    assert not set(p["extra"]) & set(flat)


def test_plan_full_regression_a_dropped_c1b_clip_is_visible():
    allc = [f"c{i:03d}" for i in range(50)]
    p = K.plan_full(allc, allc[:5], allc[5:8] + ["z"], 20)
    assert "z" in p["extra"] and set(allc[5:8]) <= set(p["head"])
    p2 = K.plan_full(allc, allc[:5], allc[5:8], 20)
    assert p2["extra"] == [] and "z" not in p2["head"]


# ------------------------------------------------------------------------------------------------ STOP rules
def test_disk_gate_stops_under_40_gb_and_reads_ok_at_40():
    assert K.disk_gate(40e9) == (True, "") and K.disk_gate(1e12)[0]
    ok, why = K.disk_gate(39.9e9)
    assert not ok and "40" in why and not K.disk_gate(0)[0]


def test_gpu_gate_stops_over_18_5_and_over_40_hours():
    h = 3600.0
    assert K.gpu_gate(10 * h, 8.5 * h)[0]                                                              # exactly 18.5 passes
    ok, why, tot = K.gpu_gate(10 * h, 8.51 * h)
    assert not ok and "18.5" in why and tot == pytest.approx(18.51)
    ok, why, _ = K.gpu_gate(30 * h, 11 * h, stop_h=100.0)                                              # the hard bar, with the soft bar out of the way
    assert not ok and "40" in why
    assert K.gpu_gate(0, K.project_gpu_s(0, 0, 14512, 4))[0]                                           # the card's own projection (14.2 h) starts under the bar


def test_projection_uses_the_measured_rate_once_blocks_are_done():
    prior = K.project_gpu_s(0, 0, 1000, 0)
    assert prior == pytest.approx(1000 * 2 * 6.5 * 3600 / 14512)
    slow = K.project_gpu_s(2000.0, 100, 1000, 0)                                                       # 20 s per clip: far over the prior
    assert slow == pytest.approx(20000.0) and slow > 5 * prior
    assert K.project_gpu_s(0, 0, 0, 4) == pytest.approx(4 * K.TRAIN_GPU_S_EST)
    assert not K.gpu_gate(0, slow * 5)[0]                                                              # a slow measured rate trips the stop


# ------------------------------------------------------------------------------------------------ c5 pair, c1r, c7
def test_c5_pair_check_same_clips_order_and_n_frames(world):
    w = _arm_world(world)
    mi, mc = f"{w['int']}/train/manifest.jsonl", f"{w['ctlr']}/train/manifest.jsonl"
    assert K.c5_pair_check(mi, mc)["ok"] and K.c5_pair_check(mi, mi)["ok"]
    assert K.sha256_file(mi) != K.sha256_file(mc)                                                      # different encoders: different manifests (md5 / bytes / int)


@pytest.mark.parametrize("mutant", ["reorder", "n_frames", "drop", "other_field"])
def test_c5_pair_check_regression_arms_read_red(world, mutant):
    w = _arm_world(world)
    mi, mc = f"{w['int']}/train/manifest.jsonl", f"{w['ctlr']}/train/manifest.jsonl"
    rows = K.read_manifest(mc)
    if mutant == "reorder":
        rows[0], rows[1] = rows[1], rows[0]
    elif mutant == "n_frames":
        rows[3]["n_frames"] = 9
    elif mutant == "drop":
        rows = rows[:-1]
    else:
        rows[2]["shapes"] = {"pool4x10": [5, 40, 9]}
    open(mc, "w").write("".join(json.dumps(r) + "\n" for r in rows))
    assert not K.c5_pair_check(mi, mc)["ok"]


def _cmp(x):
    return {"clips": 1, "clips_unequal": 1, "rows": 101, "max_abs": 0.25, "rel_l2": 0.0243 + x, "unequal_fraction": 0.2479 + x, "exact": False}


def _ledger(path, clips, shift=None, skip=()):
    with open(path, "w") as f:
        for i, c in enumerate(clips):
            if c in skip:
                continue
            f.write(json.dumps({"clip": c, "status": "OK", "cmp": _cmp(1e-9 * i + ((shift or {}).get(c, 0.0)))}) + "\n")


def test_c1r_equal_records_pass_and_one_changed_digit_reads_red(tmp_path):
    clips = [f"s{i}" for i in range(10)]
    _ledger(tmp_path / "new.jsonl", clips); _ledger(tmp_path / "old.jsonl", clips)
    r = K.c1r_check(str(tmp_path / "new.jsonl"), str(tmp_path / "old.jsonl"), clips)
    assert r["ok"] and r["n"] == 10 and r["mismatch"] == []                                            # the zero control
    _ledger(tmp_path / "new2.jsonl", clips, shift={"s4": 1e-12})                                       # one clip whose tokens moved by one ulp-scale step
    r2 = K.c1r_check(str(tmp_path / "new2.jsonl"), str(tmp_path / "old.jsonl"), clips)
    assert not r2["ok"] and r2["mismatch"] == ["s4"]
    _ledger(tmp_path / "new3.jsonl", clips, skip=("s7",))
    assert K.c1r_check(str(tmp_path / "new3.jsonl"), str(tmp_path / "old.jsonl"), clips)["mismatch"] == ["s7"]
    assert not K.c1r_check(str(tmp_path / "new.jsonl"), str(tmp_path / "old.jsonl"), [])["ok"]


def _selfcheck_dict(sha="rh0", **over):
    d = {"declared_vs_built": "PASS", "levers": {"init_ckpt": {"path": "/x", "sha256": sha, "applied": True, "skipped": None, "n_tensors": 276, "n_mismatch_after_load": 0}},
         "live": {"pass": True, "terms": {"ckpt": 1.7, "goal": 0.1, "total": 19.1}, "missing_terms": [], "dead_params": [], "control_prior_grad_sum": 0.0, "groups_grad": {"adapter": 9289.4, "S": 1.0}}}
    for k, v in over.items():
        a, b = k.split("__")
        d[a][b] = v
    return d


def test_c7_passes_the_real_shape_and_every_mutant_reads_red():
    assert K.c7_check(_selfcheck_dict(), "rh0") == []
    assert K.c7_check(_selfcheck_dict(), "rh1")                                                         # another RH: the init is not this seed's RH
    live = lambda **kw: _selfcheck_dict(live__terms={"ckpt": float("nan")}) if "nan" in kw else None
    assert K.c7_check(live(nan=1), "rh0")
    sc = _selfcheck_dict(); sc["live"]["groups_grad"]["adapter"] = 0.0
    assert any("adapter" in p for p in K.c7_check(sc, "rh0"))
    sc = _selfcheck_dict(live__control_prior_grad_sum=1e-9)
    assert any("zero control" in p for p in K.c7_check(sc, "rh0"))
    sc = _selfcheck_dict(); sc["levers"]["init_ckpt"]["n_mismatch_after_load"] = 3
    assert K.c7_check(sc, "rh0")
    sc = _selfcheck_dict(); sc["levers"]["init_ckpt"]["applied"] = False
    assert K.c7_check(sc, "rh0")
    sc = _selfcheck_dict(live__dead_params=["x.w"])
    assert K.c7_check(sc, "rh0")
    sc = _selfcheck_dict(live__pass=False)
    assert K.c7_check(sc, "rh0")
    sc = _selfcheck_dict(live__missing_terms=["wm"])
    assert K.c7_check(sc, "rh0")
    assert K.c7_check({}, "rh0")


# ------------------------------------------------------------------------------------------------ c2 for both arms
def test_ctlr_token_binds_ctlr_manifest_and_verifies(world):
    w = _arm_world(world)
    runs = _runs(w)
    sc = str(w["tmp"] / "selfcheck.json"); _selfcheck(sc)
    tree = {"stack/scripts/v8f_mini_train.py": "a" * 64}
    tp = str(w["tmp"] / "PASS_ctlr.json")
    tok = G.mint(runs["CTLr"], sc, tree, tp, cache_union=w["union"], arm="CTLr", others=[w["int"]])
    assert tok["arm"] == "CTLr" and tok["manifest_sha256"] == w["ctlr_fin"]["manifest_sha256"] != w["fin"]["manifest_sha256"]
    assert G.verify(tp, runs["CTLr"], tree, cache_union=w["union"], others=[w["int"]]) == []


def test_mint_refuses_the_wrong_arm_for_a_cache_and_the_other_arms_manifest(world):
    w = _arm_world(world)
    runs = _runs(w)
    sc = str(w["tmp"] / "selfcheck.json"); _selfcheck(sc)
    tree = {"t": "a" * 64}
    with pytest.raises(ValueError):                                                                     # INT's argv on a cache whose manifest names E0
        G.mint({"run": "INT_s0", "argv": runs["CTLr"]["argv"]}, sc, tree, str(w["tmp"] / "x.json"), cache_union=w["union"], arm="INT")
    with pytest.raises(ValueError):                                                                     # CTLr's argv on INT's cache: the encoder says E1_s0
        G.mint({"run": "CTLr_s0", "argv": runs["INT"]["argv"]}, sc, tree, str(w["tmp"] / "x.json"), cache_union=w["union"], arm="CTLr")
    same = str(w["tmp"] / "clone").replace("\\", "/")
    import shutil
    shutil.copytree(w["ctlr"], same)
    with pytest.raises(ValueError):                                                                     # a clone of the other arm's manifest
        G.mint({"run": "CTLr_s0", "argv": AV.render(f"{FIX}/CTL_s0.argv.json", 0, same, "/o", "CTLr")["argv"]}, sc, tree, str(w["tmp"] / "x.json"), cache_union=w["union"], arm="CTLr", others=[w["ctlr"]])


def test_c2_deliberate_regressions_all_red_for_int_and_ctlr(world):
    w = _arm_world(world)
    runs = _runs(w)
    sc = str(w["tmp"] / "selfcheck.json"); _selfcheck(sc)
    tree = {"t": "a" * 64}
    toks = {}
    for arm, key in (("INT", "int"), ("CTLr", "ctlr")):
        toks[arm] = str(w["tmp"] / f"PASS_{arm}.json")
        G.mint(runs[arm], sc, tree, toks[arm], cache_union=w["union"], arm=arm)
    caches = {"INT": w["int"], "CTLr": w["ctlr"]}
    regs = G.deliberate_regressions(toks, runs, tree, caches, cache_union=w["union"])
    assert sorted(regs) == ["CTLr@INT's cache", "CTLr@cache_union", "INT@CTLr's cache", "INT@cache_union"]
    assert G.all_red(regs) and all(any(p.startswith("MANIFEST") for p in v) for v in regs.values())
    # the argv at its OWN cache is the control that must read green
    assert G.verify(toks["CTLr"], runs["CTLr"], tree, cache_union=w["union"]) == [] and G.verify(toks["INT"], runs["INT"], tree, cache_union=w["union"]) == []


def test_regression_arm_of_the_regression_a_token_that_binds_the_wrong_manifest_is_caught(world):
    """If the CTLr token bound INT's manifest, 'CTLr's argv at INT's cache' would pass the manifest check: all_red must then read False (the deliberate regression is the detector)."""
    w = _arm_world(world)
    runs = _runs(w)
    sc = str(w["tmp"] / "selfcheck.json"); _selfcheck(sc)
    tree = {"t": "a" * 64}
    toks = {a: str(w["tmp"] / f"P_{a}.json") for a in ("INT", "CTLr")}
    for arm in toks:
        G.mint(runs[arm], sc, tree, toks[arm], cache_union=w["union"], arm=arm)
    t = json.load(open(toks["CTLr"])); t["manifest_sha256"] = w["fin"]["manifest_sha256"]; json.dump(t, open(toks["CTLr"], "w"))
    regs = G.deliberate_regressions(toks, runs, tree, {"INT": w["int"], "CTLr": w["ctlr"]}, cache_union=w["union"])
    assert not G.all_red(regs) and not any(p.startswith("MANIFEST") for p in regs["CTLr@INT's cache"])
    assert not G.all_red({})                                                                           # an empty set of regressions is not a pass
    t["manifest_sha256"] = K.sha256_file(f"{w['union']}/train/manifest.jsonl"); json.dump(t, open(toks["CTLr"], "w"))
    assert any("cache_union" in p for p in G.verify(toks["CTLr"], runs["CTLr"], tree, cache_union=w["union"]))


def test_verify_refuses_a_token_used_for_a_run_of_the_other_arm(world):
    w = _arm_world(world)
    runs = _runs(w)
    sc = str(w["tmp"] / "selfcheck.json"); _selfcheck(sc)
    tree = {"t": "a" * 64}
    tp = str(w["tmp"] / "P.json")
    G.mint(runs["CTLr"], sc, tree, tp, cache_union=w["union"], arm="CTLr")
    assert any("not of the token's arm" in p for p in G.verify(tp, {"run": "INT_s0", "argv": runs["CTLr"]["argv"]}, tree, cache_union=w["union"]))


# ------------------------------------------------------------------------------------------------ the full stage's phases on small caches
def _fresh_caches(world, scale_ctlr=0.9):
    """INT and CTLr caches written but NOT finished (no manifest), so assemble_caches does the finish."""
    tmp = world["tmp"]
    caches = {"INT": str(tmp / "a_int").replace("\\", "/"), "CTLr": str(tmp / "a_ctlr").replace("\\", "/")}
    ledgers = {"INT": write_all_int(world["union"], caches["INT"], world["rows"], 1.0), "CTLr": write_all_int(world["union"], caches["CTLr"], world["rows"], scale_ctlr)}
    return caches, ledgers


def test_assemble_caches_finishes_checks_c5_and_the_pair(world):
    caches, ledgers = _fresh_caches(world)
    a = FULLRUN.assemble_caches(world["union"], caches, ledgers, {"INT": world["lora"], "CTLr": None})
    assert a["PASS"] and a["c5"]["INT"]["PASS"] and a["c5"]["CTLr"]["PASS"] and a["pair"]["ok"] and a["c5"]["INT"]["n"] == 6 == a["c5"]["CTLr"]["n"]
    assert G.manifest_encoders(caches["INT"]) == {"E1_s0"} and G.manifest_encoders(caches["CTLr"]) == {"E0"}


@pytest.mark.parametrize("mutant", ["ctlr_other_field", "int_other_field", "ctlr_drop_key"])
def test_assemble_caches_regression_arms_read_red(world, mutant):
    caches, ledgers = _fresh_caches(world)
    arm = "CTLr" if mutant.startswith("ctlr") else "INT"
    p = f"{caches[arm]}/train/clips/clip04.pt"
    d = K.load_clip(p)
    if mutant.endswith("other_field"):
        d["a"] = d["a"] + 1e-3
    else:
        del d["kin3"]
    torch.save(d, p)
    row_md5 = K.md5_file(p)
    lg = [json.loads(x) for x in open(ledgers[arm])]
    for x in lg:
        if x["clip"] == "clip04":
            x["int_file"]["md5"] = row_md5                                                              # keep the manifest md5 honest: only c5's field check can catch it
    open(ledgers[arm], "w").write("".join(json.dumps(x) + "\n" for x in lg))
    a = FULLRUN.assemble_caches(world["union"], caches, ledgers, {"INT": world["lora"], "CTLr": None})
    assert not a["PASS"] and not a["c5"][arm]["PASS"]


def test_assemble_caches_pair_check_reads_red_when_a_cache_lacks_a_clip(world):
    caches, ledgers = _fresh_caches(world)
    with pytest.raises(KeyError):                                                                       # finish refuses a cache with a clip missing (not hybrid)
        lg = [x for x in open(ledgers["CTLr"]).read().splitlines()][:-1]
        open(ledgers["CTLr"], "w").write("\n".join(lg) + "\n")
        FULLRUN.assemble_caches(world["union"], caches, ledgers, {"INT": world["lora"], "CTLr": None})


def _fake_selfcheck(sha_of, **bad):
    def fn(r, outdir):
        sc = _selfcheck_dict(sha=sha_of(r["b"]))
        if bad.get("run") == r["run"]:
            sc = _selfcheck_dict(sha=sha_of(r["b"]) + "x") if bad.get("what") == "sha" else _selfcheck_dict(sha=sha_of(r["b"]), live__control_prior_grad_sum=0.5)
        json.dump(sc, open(f"{outdir}/selfcheck.json", "w"))
        return 0
    return fn


def _gate_inputs(world):
    caches, ledgers = _fresh_caches(world)
    FULLRUN.assemble_caches(world["union"], caches, ledgers, {"INT": world["lora"], "CTLr": None})
    runs = []
    for name in K.RUN_ORDER:
        arm, b = name.split("_s")[0], int(name.split("_s")[1])
        runs.append({"run": name, "arm": arm, "b": b, "argv_dict": AV.render(f"{FIX}/CTL_s{b}.argv.json", b, caches[arm], str(world["tmp"] / "out"), arm)})
    return caches, runs


def test_gate_phase_mints_four_tokens_and_the_regressions_are_red(world):
    caches, runs = _gate_inputs(world)
    sha_of = lambda b: f"rh{b}"
    g = FULLRUN.gate_phase(runs, caches, _fake_selfcheck(sha_of), sha_of, {"t": "a" * 64}, str(world["tmp"] / "gate"), union=world["union"])
    assert sorted(g["tokens"]) == sorted(K.RUN_ORDER) and all(os.path.isfile(p) for p in g["tokens"].values())
    assert len(g["regressions"]) == 8 and G.all_red(g["regressions"]) and all(v == [] for v in g["c7"].values())      # 2 seeds x 2 arms x 2 targets
    for r in runs:
        assert G.verify(g["tokens"][r["run"]], r["argv_dict"], {"t": "a" * 64}, cache_union=world["union"], others=[caches[o] for o in caches if o != r["arm"]]) == []


@pytest.mark.parametrize("what", ["sha", "control"])
def test_gate_phase_regression_arms_read_red(world, what):
    caches, runs = _gate_inputs(world)
    sha_of = lambda b: f"rh{b}"
    with pytest.raises(RuntimeError):
        FULLRUN.gate_phase(runs, caches, _fake_selfcheck(sha_of, run="CTLr_s1", what=what), sha_of, {"t": "a" * 64}, str(world["tmp"] / "gate"), union=world["union"])


def test_gate_phase_fails_when_the_selfcheck_does_not_run(world):
    caches, runs = _gate_inputs(world)
    with pytest.raises(RuntimeError):
        FULLRUN.gate_phase(runs, caches, lambda r, d: 1, lambda b: "x", {"t": "a" * 64}, str(world["tmp"] / "gate"), union=world["union"])
