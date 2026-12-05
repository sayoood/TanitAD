#!/usr/bin/env python3
"""test_vdt.py: the VDT head trainer (refe/vdt_train.py), its launch-gate profiles (refe/vdt_gate.py) and their deliberate regressions.  Prints ZZVDT_PASS on success.
A tiny REFe (2 cameras, width 32) and a synthetic label store / frame tree stand in for C1 and the real store; the gate runs the REAL build / smoke / ckpt subprocesses on them.
  python refe/test_vdt.py [--fast]      (--fast is what G-SUITE runs; the same checks, kept as a flag so the suite entry reads like the other profiles')
"""
import hashlib
import itertools
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
import numpy as np  # noqa: E402
import torch  # noqa: E402
import aux_drivable_head as AUX  # noqa: E402
import aux_label_store as ALS  # noqa: E402
import gate_checks as C  # noqa: E402
import vdt_gate as V  # noqa: E402
import vdt_train as T  # noqa: E402
import build_frame_index as BFI  # noqa: E402

RESULTS = []
TINY = {"width": 32, "depth": 2, "heads": 2, "img_h": 32, "img_w": 64, "n_cameras": 2, "cameras": ["CAM_F0", "CAM_L0"], "lora_rank": 4, "reg_heads": 2}
CAMS = ("CAM_F0", "CAM_L0")
TMP = Path(tempfile.mkdtemp(prefix="vdt_test_"))


def check(name, ok, detail=""):
    RESULTS.append((name, bool(ok), detail))
    print(("PASS " if ok else "FAIL ") + name + (f"  [{detail}]" if detail else ""), flush=True)


def sha_file(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


# ============================================================================================ fixture
def make_fixture(root: Path, n_logs=8, per_log=6, n_excl=2):
    import cv2
    rng = np.random.default_rng(0)
    store, nts, frames = root / "store", root / "navtest_store", root / "frames"
    files, logs = {}, [f"2021.01.01.00.00.{i:02d}_veh-00_0000_0001" for i in range(n_logs)]
    for lg in logs:
        items = []
        for k in range(per_log):
            tok = f"{int(rng.integers(1 << 62)):016x}"
            lab = (rng.integers(-30, 60, size=(160, 128))).astype(np.int8)
            items.append({"t": tok, "blob": ALS.encode_sdf(lab), "s": "bank", "p": 0, "q": None})
            for c in CAMS:
                d = frames / lg / c
                d.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(d / f"{tok}.jpg"), rng.integers(0, 255, size=(36, 70, 3), dtype=np.uint8))
        import sqlite3
        dbp = root / "db" / f"{lg}.db"
        dbp.parent.mkdir(exist_ok=True)
        con = sqlite3.connect(dbp)
        con.execute("CREATE TABLE lidar_pc (token BLOB, timestamp INTEGER)")
        con.execute("CREATE TABLE camera (token BLOB, channel TEXT)")
        con.execute("CREATE TABLE image (timestamp INTEGER, filename_jpg TEXT, camera_token BLOB)")
        for ci, c in enumerate(CAMS):
            con.execute("INSERT INTO camera VALUES (?,?)", (bytes([ci + 1]), c))
        for k, it in enumerate(items):
            t = 1000000 + k * 100000
            con.execute("INSERT INTO lidar_pc VALUES (?,?)", (bytes.fromhex(it["t"]), t))
            for ci, c in enumerate(CAMS):
                con.execute("INSERT INTO image VALUES (?,?,?)", (t + 7000, f"{lg}/{c}/{it['t']}.jpg", bytes([ci + 1])))
        con.commit()
        con.close()
        nbytes, sha = ALS.write_shard(store / "shards" / f"{lg}.aux1", lg, "us-nv-las-vegas-strip", items)
        files[f"shards/{lg}.aux1"] = {"bytes": nbytes, "sha256": sha, "n": per_log, "map": "us-nv-las-vegas-strip"}
    store_sha = hashlib.sha256("\n".join(f"{k}:{v['sha256']}" for k, v in sorted(files.items())).encode()).hexdigest()
    man = {"schema": ALS.SCHEMA, "raster": ALS.raster_spec(), "counts": {"stored_keys": n_logs * per_log, "logs": n_logs}, "store_sha256": store_sha, "files": files, "leakage": {"token_intersection": 0, "log_intersection": 0}}
    (store / "manifest.json").write_text(json.dumps(man), encoding="utf-8")
    nts.mkdir(parents=True)
    (nts / "manifest.json").write_text(json.dumps({"files": {"shards/2021.02.02.00.00.00_veh-01_0000_0001.aux1": {}, "shards/2021.02.02.00.00.01_veh-01_0000_0001.aux1": {}}}), encoding="utf-8")
    excl = sorted(logs)[:n_excl]
    lst = root / "HC.txt"
    lst.write_bytes(("\n".join(excl) + "\n").encode())
    incl = sorted(logs)[2:7]                                  # POOL50 stand-in: 5 logs (30 keys); logs[7] is in neither HC40 nor the pool
    inc = root / "POOL.txt"
    inc.write_bytes(("\n".join(incl) + "\n").encode())
    # B1b: the OpenScene-metadata stand-in ({token: {cam: rel}} per log) and the vdt_frame_index/1 file built from it by build_frame_index.build (parity against the synthetic DB rule runs inside)
    meta = root / "meta"
    meta.mkdir()
    import sqlite3 as _sq
    for lg in logs:
        con = _sq.connect(root / "db" / f"{lg}.db")
        toks = [bytes(t).hex() for (t,) in con.execute("SELECT token FROM lidar_pc")]
        con.close()
        (meta / f"{lg}.json").write_text(json.dumps({tok: {c: f"{lg}/{c}/{tok}.jpg" for c in CAMS} for tok in toks}), encoding="utf-8")
    idx = root / "frame_index.json"
    rc = BFI.build(logs, [str(meta)], str(idx), str(root / "frame_index_report.json"), store=str(store), db_root=str(root / "db"), cams=CAMS, verbose=False)
    assert rc == 0, f"the synthetic frame index did not build (rc {rc})"
    from model import REFe, REFeConfig
    torch.manual_seed(7)
    cfg = REFeConfig(**{**TINY, "cameras": tuple(TINY["cameras"])})
    ck = root / "tiny.pt"
    torch.save({"model": REFe(cfg).state_dict(), "meta": {}}, ck)
    return {"root": root, "store": store, "nts": nts, "frames": frames, "list": lst, "excl": excl, "logs": logs, "inc": inc, "incl": incl, "inc_sha": sha_file(inc), "store_sha": store_sha, "ckpt": ck, "ckpt_sha": sha_file(ck), "list_sha": sha_file(lst),
            "pins": {"pinned_sha256": store_sha, "pinned_keys": n_logs * per_log}, "cfg": cfg,
            "meta": meta, "idx": idx, "idx_sha": sha_file(idx)}


def argv_for(fx, out, arm="s0", updates=3, extra=(), inc=None, inc_sha=None, db=False, idx=None, idx_sha=None):
    seed = {"s0": 0, "s1": 1, "shuf": 0}[arm]
    a = ["--ckpt", str(fx["ckpt"]), "--ckpt-sha256", fx["ckpt_sha"], "--labels", str(fx["store"]), "--exclude-logs", str(fx["list"]), "--exclude-sha256", fx["list_sha"],
         "--include-logs", str(inc or fx["inc"]), "--include-sha256", inc_sha or fx["inc_sha"], "--navtest-store", str(fx["nts"]), "--frames", str(fx["frames"]),
         *(["--db-root", str(fx["root"] / "db")] if db else ["--frame-index", str(idx or fx["idx"]), "--frame-index-sha256", idx_sha or fx["idx_sha"]]), "--calib", "", "--out", str(out), "--seed", str(seed), "--max-updates", str(updates), "--batch", "4",
         "--accum", "1", "--epochs", "2", "--lr", "0.0002", "--w-aux", "0.1", "--warmup", "50", "--aux-tap", "visual", "--aux-depth", "2", "--aux-feed", "off", "--backbone", "vitl16", "--workers", "0"]
    if arm == "shuf":
        a += ["--shuffle-seed", "0"]
    return a + list(extra)


def tiny_prof(fx, arm="s0"):
    P = V.profiles(ckpt_sha256=fx["ckpt_sha"], exclude_sha256=fx["list_sha"], hc40_logs=len(fx["excl"]), include_sha256=fx["inc_sha"], include_logs=len(fx["incl"]), pool_keys=30, frame_index_sha256=fx["idx_sha"])[V.PROFILE_NAME[arm]]
    P = dict(P, store_sha256=fx["store_sha"], suite=[])
    return P


def set_env(fx):
    os.environ["VDT_TEST_MODEL_CFG"] = json.dumps(TINY)
    os.environ["VDT_TEST_STORE_PINS"] = json.dumps(fx["pins"])


# ============================================================================================ tests
def t_recipe_and_sampler(fx):
    # the schedule is scorer_finetune.py:3003 at the head's peak lr
    ref = lambda u, lr, w, tot: lr * (u + 1) / w if u < w else lr * 0.5 * (1 + np.cos(np.pi * (u - w) / max(tot - w, 1)))
    check("R1 lr schedule == scorer_finetune warm-up + cosine", all(abs(T.lr_at(u, 2e-4, 50, 10000) - ref(u, 2e-4, 50, 10000)) < 1e-18 for u in (0, 10, 49, 50, 500, 9999)))
    # the sampler: vdt_frame_cost.draws replicates the trainer's DataLoader order, over the same sorted key index
    import vdt_frame_cost as FC
    blocked = sorted(set(fx["logs"]) - set(fx["incl"]))
    src = T.VdtLabelSource(str(fx["store"]), blocked, **fx["pins"])
    idx = T.KeyIndex(src, blocked)
    class D(torch.utils.data.Dataset):
        def __len__(self): return len(idx)
        def __getitem__(self, i): return i
    g = torch.Generator().manual_seed(5)
    dl = torch.utils.data.DataLoader(D(), batch_size=4, shuffle=True, generator=g, drop_last=True)
    got = [i for b in itertools.islice(iter(dl), 3) for i in b.tolist()]
    counts = {lg: int(src._files[f"shards/{lg}.aux1"]["n"]) for lg in src._files and fx["logs"]}
    want, pos, logs, tot = FC.draws(counts, set(blocked), 5, 12, batch=4)
    check("R2 frame-cost sampler == the trainer's DataLoader order", got == want.tolist() and tot == len(idx), f"{got[:4]} vs {want.tolist()[:4]}")
    # key_at is the (sorted log, sorted token) enumeration
    ks = [idx.key_at(i) for i in range(len(idx))]
    check("R3 KeyIndex enumerates every non-excluded key once", len(set(ks)) == len(idx) == 30 and not any(k[0] not in fx["incl"] for k in ks) and ks == sorted(ks))
    try:
        src.label(fx["excl"][0], ks[0][1])
        check("R4 a label of an HC40 log cannot be read", False)
    except AssertionError:
        check("R4 a label of an HC40 log cannot be read", True)
    try:
        src.label(fx["logs"][7], ks[0][1])
        check("R5 a label of a store log outside POOL50 cannot be read", False)
    except AssertionError:
        check("R5 a label of a store log outside POOL50 cannot be read", True)


def t_ctx_and_probe(fx):
    from model import REFe
    torch.manual_seed(1)
    m = T.freeze(REFe(fx["cfg"]))
    img = torch.rand(3, 2, 3, 32, 64)
    cal = None
    p = T.ctx_parity(m, img, cal, "cpu")
    check("E1 visual_ctx == the full forward's visual_ctx, bit for bit", p["n_scene_proj_calls"] == 2 and p["max_abs_diff"] == 0.0, str(p))
    os.environ["VDT_MUTATE_CTX_TAP"] = "1"
    p2 = T.ctx_parity(m, img, cal, "cpu")
    os.environ.pop("VDT_MUTATE_CTX_TAP")
    check("E2 mutation: a head reading another tensor makes the parity RED", p2["max_abs_diff"] > 0.0, f"{p2['max_abs_diff']:.3g}")
    aux = AUX.AuxDrivable(AUX.AuxDrivableConfig(w_aux=0.1, depth=2, seed=0))
    lab = torch.from_numpy(np.random.default_rng(0).integers(-30, 60, size=(3, 160, 128)).astype(np.int8))
    batch = (img, torch.zeros(3, 0, dtype=torch.float64), lab, torch.ones(3, dtype=torch.bool))
    live = T.grad_probe(m, aux, batch, "cpu", scope="all")
    check("G1 head gradient non-zero on EVERY head parameter", live["head_grad_abs"] > 0 and live["head_n_with_grad"] == live["head_n"], f"{live['head_grad_abs']:.3g}")
    check("G2 C1's trunk gradient EXACTLY 0.0 (every parameter armed)", live["trunk_n_with_grad"] == 0 and live["trunk_grad_abs_max"] == 0.0 and live["trunk_n_armed"] == sum(1 for _ in m.parameters()))
    pos = T.grad_probe(m, aux, batch, "cpu", scope="all", detach=False)
    check("G3 positive control: ctx left attached -> the trunk DOES get a gradient (the zero above is a reading)", pos["trunk_grad_abs_max"] > 0 and pos["trunk_n_with_grad"] > 0, f"{pos['trunk_grad_abs_max']:.3g}")
    z = T.grad_probe(m, aux, batch, "cpu", scope="all", w_aux=0.0)
    check("G4 weight-0 control: head grad tensors exist and are EXACTLY 0.0", z["head_grad_abs"] == 0.0 and z["head_n_with_grad"] == z["head_n"])
    pj = T.grad_probe(m, aux, batch, "cpu", scope="proj")
    check("G5 scope 'proj' (the real-C1 path) reads the same: head > 0, scene_proj 0.0", pj["head_grad_abs"] > 0 and pj["trunk_grad_abs_max"] == 0.0 and pj["trunk_n_armed"] > 0)
    for env, field, bad in (("VDT_MUTATE_TRUNK_LEAK", "trunk_grad_abs_max", lambda v: v > 0), ("VDT_MUTATE_DROP_LOSS", "head_grad_abs", lambda v: v == 0.0)):
        os.environ[env] = "1"
        r = T.grad_probe(m, aux, batch, "cpu", scope="all")
        os.environ.pop(env)
        check(f"G6 mutation {env} turns the probe RED", bad(r[field]), f"{field}={r[field]:.3g}")
    check("G7 the probe left no gradient and no requires_grad behind", all(p.grad is None and not p.requires_grad for p in m.parameters()) and all(p.grad is None for p in aux.parameters()))


def t_run_paths(fx):
    set_env(fx)
    # build-only: the facts
    out = TMP / "b0"
    rc = T.run(argv_for(fx, out) + ["--build-only"])
    b = json.loads((out / "built.json").read_text())
    check("B1 build-only writes built.json with the exclusion audit", rc == 0 and b["audit"]["pool_logs_in_excluded"] == 0 and b["audit"]["pool_keys"] == 30 and b["audit"]["store_keys_in_excluded_logs"] == 12 and b["audit"]["store_keys_blocked"] == 18 and b["audit"]["include_logs"] == 5
          and b["audit"]["pool_logs_outside_include"] == 0 and b["audit"]["include_logs_in_excluded"] == 0 and b["audit"]["include_logs_in_navtest"] == 0 and b["include_sha256"] == fx["inc_sha"], json.dumps(b["audit"]))
    check("B2 built: head 2,440,450 params all in the optimiser, 0 trunk params in it, AdamW", b["head_params"] == 2440450 == b["head_params_in_optimiser"] and b["trunk_params_in_optimiser"] == 0 and b["trunk_params_requiring_grad"] == 0 and b["optimizer"] == "AdamW")
    # smoke on real files
    out = TMP / "s0"
    rc = T.run(argv_for(fx, out, extra=["--smoke-steps", "3", "--smoke-batch", "2"]))
    d = json.loads((out / "done.json").read_text())
    rows = [json.loads(x) for x in (out / "smoke.jsonl").read_text().splitlines()]
    tr = [r for r in rows if r["event"] == "train"]
    check("S1 smoke: 3 updates, finite terms, head grad > 0 each update", rc == 0 and len(tr) == 3 and all(np.isfinite(r["bce"]) and np.isfinite(r["huber"]) and r["head_grad_abs"] > 0 for r in tr))
    check("S2 smoke: C1 (trunk) state sha256 identical before == after == the build's", d["trunk_unchanged"] and d["trunk_state_sha256_before"] == b["trunk_state_sha256"])
    ck = torch.load(out / "aux_drv.pt", map_location="cpu", weights_only=False)
    import vdac_postgate as PG
    bad = PG.judge(ck, 3, 2440450)
    check("S3 aux_drv.pt is aux_drv/1 and passes the post-training gate (every head param has Adam state, non-zero moments, step 3)", ck["format"] == "aux_drv/1" and not bad, str(bad)[:200])
    # determinism and seed reach
    out2 = TMP / "s0b"
    T.run(argv_for(fx, out2, extra=["--smoke-steps", "3", "--smoke-batch", "2"]))
    h = lambda p: torch.load(p / "aux_drv.pt", map_location="cpu", weights_only=False)["head"]
    same = all(torch.equal(x, y) for x, y in zip(h(out).values(), h(out2).values()))
    out3 = TMP / "s1"
    T.run(argv_for(fx, out3, arm="s1", extra=["--smoke-steps", "3", "--smoke-batch", "2"]))
    diff = any(not torch.equal(x, y) for x, y in zip(h(out).values(), h(out3).values()))
    check("S4 two runs of one argv give one head; another seed gives another", same and diff)
    # shuffle arm
    out = TMP / "sh"
    T.run(argv_for(fx, out, arm="shuf", extra=["--build-only"]))
    b = json.loads((out / "built.json").read_text())["shuffle"]
    check("S5 HT-SHUF: a derangement of exactly the 30 training keys, 0 fixed points, no HC40 / navtest label reachable", b["seed"] == 0 and b["keys"] == 30 and b["fixed_points"] == 0 and b["domain_has_excluded"] == 0 and b["range_has_excluded"] == 0 and b["domain_equals_pool"])
    # refusals
    os.environ.pop("VDT_TEST_MODEL_CFG")
    os.environ.pop("VDT_TEST_STORE_PINS")
    for nm, ex, why in (("no token", [], "no launch-gate token"), ("default lever", None, "must be NAMED")):
        a = argv_for(fx, TMP / f"r_{nm[:2]}")
        if ex is None:
            a[a.index("--batch") + 1] = "0"
        try:
            T.run(a)
            check(f"X1 a real run is refused ({nm})", False)
        except SystemExit as e:
            check(f"X1 a real run is refused ({nm})", why in str(e), str(e)[:90])
    os.environ["VDT_TEST_MODEL_CFG"] = json.dumps(TINY)
    try:
        T.run(argv_for(fx, TMP / "r_env"))
        check("X2 a real run under a VDT_TEST_ / VDT_MUTATE_ switch is refused", False)
    except SystemExit as e:
        check("X2 a real run under a VDT_TEST_ / VDT_MUTATE_ switch is refused", "never runs under" in str(e) or "switch" in str(e), str(e)[:90])
    set_env(fx)
    a = argv_for(fx, TMP / "r_sha2", extra=["--build-only"])
    a[a.index("--ckpt-sha256") + 1] = "0" * 64
    try:
        T.run(a)
        check("X3 a checkpoint whose bytes do not hash to --ckpt-sha256 is refused", False)
    except SystemExit as e:
        check("X3 a checkpoint whose bytes do not hash to --ckpt-sha256 is refused", "is not the declared" in str(e))


def t_include(fx):
    set_env(fx)
    a = argv_for(fx, TMP / "i_sha", extra=["--build-only"])
    a[a.index("--include-sha256") + 1] = "0" * 64
    try:
        T.run(a)
        check("I1 a --include-logs file whose bytes do not hash to --include-sha256 is refused", False)
    except SystemExit as e:
        check("I1 a --include-logs file whose bytes do not hash to --include-sha256 is refused", "is not the declared" in str(e), str(e)[:90])
    # a pool that overlaps HC40 / names a log the store lacks: the build records it (the gate's G-DVB judges it; a real run REFUSES on the same audit)
    bad = TMP / "POOL_bad.txt"
    bad.write_bytes(("\n".join(fx["incl"] + [fx["excl"][0], "2021.09.09.00.00.00_veh-99_0000_0001"]) + "\n").encode())
    out = TMP / "i_bad"
    T.run(argv_for(fx, out, extra=["--build-only"], inc=bad, inc_sha=sha_file(bad)))
    au = json.loads((out / "built.json").read_text())["audit"]
    check("I2 audit: an include list holding an HC40 log and a log the store lacks is visible (1 in HC40, 5 + 2 listed, 6 in the store)",
          au["include_logs_in_excluded"] == 1 and au["include_logs"] == 7 and au["include_logs_in_store"] == 6, json.dumps(au))
    P = tiny_prof(fx)
    st = {}
    out2 = TMP / "gate_i_bad"
    argv = argv_for(fx, out2 / "run", inc=bad, inc_sha=sha_file(bad))
    P2 = dict(P, include_sha256=sha_file(bad))
    V.run_checks(P2, argv, str(HERE.parent), out2, want=["G-DVB"], emit=lambda ev: st.update({ev["check"]: ev["status"]}),
                 data={"--ckpt": {"sha256": fx["ckpt_sha"]}, "--exclude-logs": {"sha256": fx["list_sha"]}, "--include-logs": {"sha256": sha_file(bad)}, "--frame-index": {"sha256": fx["idx_sha"]}})
    check("I3 G-DVB FAILS on that pool", st.get("G-DVB") == "FAIL", str(st))
    # no flag reaches the trainer without its G-DVB entry
    dests = {x.dest for x in T.build_parser()._actions if x.dest != "help"}
    check("I4 every parser dest (incl. include_logs / include_sha256) has a G-DVB entry, and the include flags are data / built",
          dests <= set(V.DVB) and V.DVB["include_logs"] == "data" and V.DVB["include_sha256"] == "built" and "--include-logs" in V.DATA_FLAGS)


class _Ints(torch.utils.data.Dataset):
    def __init__(self, n):
        self.n = n

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        return i


def epoch_orders(n, batch, seed, updates, reshuffle=True):
    """drive T.EpochStream exactly as the trainer's loop does; -> (list of per-batch index lists, epochs completed).  reshuffle=False is the DELIBERATE REGRESSION: the generator is re-seeded for
    each epoch, so every epoch replays the first."""
    g = torch.Generator().manual_seed(seed)
    dl = torch.utils.data.DataLoader(_Ints(n), batch_size=batch, shuffle=True, generator=g, drop_last=True, num_workers=0)
    st = T.EpochStream(dl)
    out = []
    while len(out) < updates:
        if not reshuffle and st.epoch == 0 and len(out) == n // batch:
            # end the epoch the way EpochStream.next() does (the leftover draw of a drop_last epoch also advances the generator: RandomSampler's trailing randperm), THEN re-seed and re-iterate
            try:
                next(st.it)
            except StopIteration:
                pass
            g.manual_seed(seed)
            st.epoch, st.it = st.epoch + 1, iter(dl)
        out.append(st.next().tolist())
    return out, st.epoch


def t_epochs(fx):
    """AMENDMENT_2 item 2: 10,000 updates at batch 8 over the 49,841-key pool = 1.6 epochs; each epoch a fresh shuffle from the seed's generator, drop_last, the loader never exhausted."""
    N, B, U = 49841, 8, 10000
    spe = N // B
    check("W1 arithmetic: 49,841 // 8 = 6,230 batches per epoch, 2 epochs = 12,460 >= 10,000 > 6,230 (so one epoch is NOT enough, two are)", spe == 6230 and 2 * spe == 12460 >= U > spe)
    bat, ep = epoch_orders(N, B, 0, U)
    e0 = [i for b in bat[:spe] for i in b]
    e1 = [i for b in bat[spe:] for i in b]
    check("W2 update 10,000 is reached without exhausting the loader: 10,000 batches of exactly 8, 1 epoch rolled over", len(bat) == U and all(len(b) == B for b in bat) and ep == 1)
    check("W3 drop_last: epoch 1 draws 6,230 x 8 = 49,840 DISTINCT frames (the 1 leftover is dropped, none repeats)", len(e0) == 49840 and len(set(e0)) == 49840 and set(e0) <= set(range(N)))
    check("W4 epoch 2 (3,770 batches = 30,160 draws) repeats no frame inside the epoch and is a DIFFERENT permutation from epoch 1", len(e1) == 30160 and len(set(e1)) == 30160 and e1 != e0[:len(e1)])
    bat2, _ = epoch_orders(N, B, 0, U)
    bat3, _ = epoch_orders(N, B, 1, U)
    check("W5 the shuffle is the seed's: the same seed replays the same 10,000 batches; another seed gives other batches", bat2 == bat and bat3 != bat)
    batm, _ = epoch_orders(N, B, 0, U, reshuffle=False)
    em1 = [i for b in batm[spe:] for i in b]
    check("W6 mutation: a sampler that replays epoch 1 is caught by W4's own test (epoch 2 == the head of epoch 1)", em1 == e0[:len(em1)] and not (len(set(em1)) == 30160 and em1 != e0[:len(em1)]))
    g = torch.Generator().manual_seed(0)
    plain = iter(torch.utils.data.DataLoader(_Ints(N), batch_size=B, shuffle=True, generator=g, drop_last=True))
    n_plain = sum(1 for _ in plain)
    check("W7 control: a single pass over the loader ends at 6,230 batches (so without EpochStream update 6,231 would raise StopIteration)", n_plain == spe)
    # the real run() loop: a smoke longer than one epoch of the keys that have frames (18 keys, batch 2 = 9 batches per epoch)
    set_env(fx)
    out = TMP / "ep_smoke"
    rc = T.run(argv_for(fx, out, extra=["--smoke-steps", "12", "--smoke-batch", "2"]))
    rows = [json.loads(x) for x in (out / "smoke.jsonl").read_text().splitlines()]
    tr = [r for r in rows if r["event"] == "train"]
    d = json.loads((out / "done.json").read_text())
    check("W8 the real trainer loop crosses an epoch boundary: 12 updates, epoch 0 for updates 1-9, epoch 1 for 10-12, epochs_completed 1",
          rc == 0 and len(tr) == 12 and [r["epoch"] for r in tr] == [0] * 9 + [1] * 3 and d["epochs_completed"] == 1 and d["updates"] == 12, str([r["epoch"] for r in tr]))
    # the registered recipe is reachable on the real pool size
    P = V.profiles()["refe_vdt_s0"]
    check("W9 the registered profiles pin POOL50 (sha 228af37c, 524 logs, 49,841 keys) and --epochs 2", P["required_flags"]["--include-sha256"].startswith("228af37c") and P["include_logs"] == 524
          and P["pool_keys"] == 49841 and P["required_flags"]["--epochs"] == "2" and all(V.profiles()[n]["required_flags"]["--epochs"] == "2" for n in V.profiles()))
    # a launch whose updates exceed the plan is refused by the trainer's own arithmetic (build-only exercises it): 2 epochs x (30 // 4 = 7) = 14 batches
    a = argv_for(fx, TMP / "ep_over", extra=["--build-only"])
    a[a.index("--max-updates") + 1] = "15"
    try:
        T.run(a)
        check("W10 max-updates beyond epochs x steps-per-epoch is REFUSED", False)
    except SystemExit as e:
        check("W10 max-updates beyond epochs x steps-per-epoch is REFUSED", "exceed" in str(e), str(e)[:100])


def run_gate_all(fx, arm, name, expect_fail_check, argv=None, which=None):
    """run the profile's checks under a deliberate-regression arm; the named check must FAIL"""
    set_env(fx)
    P = tiny_prof(fx, "shuf" if (argv and "--shuffle-seed" in argv) else "s0")
    out = TMP / f"gate_{name}"
    argv = argv or argv_for(fx, out / "run")
    st = {}
    want = which or [expect_fail_check]
    def emit(ev):
        st[ev["check"]] = ev["status"]
    data = {"--ckpt": {"sha256": fx["ckpt_sha"]}, "--exclude-logs": {"sha256": fx["list_sha"]}, "--include-logs": {"sha256": fx["inc_sha"]}, "--frame-index": {"sha256": fx["idx_sha"]}}
    V.run_checks(P, argv, str(HERE.parent), out, want=want, emit=emit, arm=arm, data=data)
    return st


def t_gate(fx):
    base = run_gate_all(fx, None, "base", None, which=["G-HYG", "G-DVB", "G-LIVE", "G-EVAL", "G-CKPT", "G-SUITE"])
    check("GATE base: every check PASSES on the unmutated tiny fixture", set(base.values()) == {"PASS"} and len(base) == 6, str(base))
    shuf_argv = argv_for(fx, TMP / "gate_shufbase" / "run", arm="shuf")
    sb = run_gate_all(fx, None, "shufbase", None, argv=shuf_argv, which=["G-DVB"])
    check("GATE base (HT-SHUF arm): G-DVB PASSES (a derangement of the training keys)", sb == {"G-DVB": "PASS"}, str(sb))
    arms = [("vdt_hyg_cfg_guard_removed", "G-HYG", None), ("vdt_hyg_undeclared_read", "G-HYG", None), ("vdt_dvb_lr_drift", "G-DVB", None), ("vdt_dvb_new_flag", "G-DVB", None),
            ("VDT_MUTATE_NOEXCLUDE", "G-DVB", None), ("vdt_dvb_include_ignored", "G-DVB", None), ("vdt_dvb_epochs_drift", "G-DVB", None), ("vdt_dvb_index_key_dropped", "G-DVB", None), ("vdt_dvb_index_sha_unbound", "G-DVB", None), ("vdt_dvb_shuf_fixed_point", "G-DVB", shuf_argv), ("vdt_live_head_detached", "G-LIVE", None), ("VDT_MUTATE_TRUNK_LEAK", "G-LIVE", None),
            ("VDT_MUTATE_TRUNK_DRIFT", "G-LIVE", None), ("VDT_MUTATE_CTX_TAP", "G-EVAL", None), ("vdt_ckpt_head_dropped", "G-CKPT", None), ("suite_failing_test", "G-SUITE", None)]
    for arm, chk, av in arms:
        st = run_gate_all(fx, arm, arm, chk, argv=av)
        check(f"GATE regression {arm} makes {chk} FAIL", st.get(chk) == "FAIL", str(st))


def t_refusals_and_profiles(fx):
    P = V.profiles()
    check("P1 three profiles registered, runner vdt, C1 / HC40 / store pins", sorted(P) == ["refe_vdt_s0", "refe_vdt_s1", "refe_vdt_shuf"] and all(p["runner"] == "vdt" and p["ckpt_sha256"] == T.C1_SHA256 and p["exclude_sha256"] == V.HC40_SHA256 for p in P.values()))
    pr = {n: P[n]["required_flags"] for n in P}
    check("P3 registered recipe", pr["refe_vdt_s0"]["--max-updates"] == "10000" and pr["refe_vdt_s1"]["--seed"] == "1" and pr["refe_vdt_shuf"]["--max-updates"] == "2000" and pr["refe_vdt_shuf"]["--shuffle-seed"] == "0" and "--shuffle-seed" not in pr["refe_vdt_s0"]
          and pr["refe_vdt_s0"]["--batch"] == "8" and pr["refe_vdt_s0"]["--lr"] == "0.0002" and pr["refe_vdt_s0"]["--w-aux"] == "0.1")
    prof = tiny_prof(fx)
    prof["required_flags"] = {**prof["required_flags"], "--batch": "4", "--workers": "0", "--max-updates": "3"}          # the tiny fixture's sizes
    good = argv_for(fx, TMP / "fresh_out")
    check("P4 a registered argv has no refusal", V.refusals(prof, good) == [], str(V.refusals(prof, good))[:200])
    bad1 = V.refusals(prof, good + ["--smoke-steps", "5"])
    check("P5 a control flag in a launch argv is refused", any("--smoke-steps" in r for r in bad1))
    g2 = list(good)
    g2[g2.index("--lr") + 1] = "0.001"
    check("P6 a drifted pinned value is refused", any("PINS --lr" in r for r in V.refusals(prof, g2)))
    g3 = [x for i, x in enumerate(good) if not (x == "--w-aux" or (i and good[i - 1] == "--w-aux"))]
    check("P7 a lever left to its disabling default (--w-aux unnamed) is refused", any("--w-aux" in r and "NAME" in r for r in V.refusals(prof, g3)))
    check("P8 --shuffle-seed in the HT-s0 argv is refused", any("--shuffle-seed" in r for r in V.refusals(prof, good + ["--shuffle-seed", "0"])))
    ps = V.profile_name_for_argv(good), V.profile_name_for_argv(argv_for(fx, "x", arm="shuf")), V.profile_name_for_argv(argv_for(fx, "x", arm="s1"))
    check("P9 profile_name_for_argv", ps == ("refe_vdt_s0", "refe_vdt_shuf", "refe_vdt_s1"), str(ps))


def _without(av, *flags):
    """argv minus the named flags and their values"""
    return [x for i, x in enumerate(av) if x not in flags and not (i and av[i - 1] in flags)]


def t_frame_index(fx):
    set_env(fx)
    cams = CAMS
    fi = T.FileFrameIndex(str(fx["idx"]), fx["idx_sha"], cams)
    db = T.DbFrameIndex(str(fx["root"] / "db"), cams)
    keys = [(lg, t) for lg in fx["logs"] for t in BFI.shard_tokens(str(fx["store"]), lg)]
    same = sum(1 for lg, t in keys if fi.names(lg, t) == db.names(lg, t))
    check("F1 index lookup == the nuPlan-DB rule on every key of a synthetic DB (48 keys)", same == len(keys) == 48, f"{same}/{len(keys)}")
    lg0, t0 = keys[0]
    for what, fn in (("token", lambda: fi.names(lg0, "f" * 16)), ("log", lambda: fi.names("2020.00.00.00.00.00_veh-00_0000_0001", t0))):
        try:
            fn()
            check(f"F2 a {what} missing from the index is REFUSED", False)
        except T.FrameIndexMiss as e:
            check(f"F2 a {what} missing from the index is REFUSED (FrameIndexMiss, not a KeyError / FileNotFoundError that a skip could catch)", not isinstance(e, (KeyError, FileNotFoundError)), str(e)[:80])
    try:
        T.FileFrameIndex(str(fx["idx"]), "0" * 64, cams)
        check("F3 an index whose bytes do not hash to the declared sha256 is refused", False)
    except SystemExit as e:
        check("F3 an index whose bytes do not hash to the declared sha256 is refused", "is not the declared" in str(e))
    try:
        T.run(argv_for(fx, TMP / "f_sha", extra=["--build-only"], idx_sha="0" * 64))
        check("F3b run() refuses a wrong --frame-index-sha256", False)
    except SystemExit as e:
        check("F3b run() refuses a wrong --frame-index-sha256", "is not the declared" in str(e), str(e)[:90])
    both = argv_for(fx, TMP / "f_both", extra=["--build-only", "--db-root", str(fx["root"] / "db")])
    nosha = _without(argv_for(fx, TMP / "f_nosha", extra=["--build-only"]), "--frame-index-sha256")
    neither = _without(argv_for(fx, TMP / "f_none", extra=["--build-only"]), "--frame-index", "--frame-index-sha256")
    for nm, av, key in (("both --db-root and --frame-index", both, "exactly one"), ("--frame-index without its sha256", nosha, "needs --frame-index-sha256"), ("no frame-map source", neither, "exactly one")):
        try:
            T.run(av)
            check(f"F4 {nm} is refused", False)
        except SystemExit as e:
            check(f"F4 {nm} is refused", key in str(e), str(e)[:90])
    out = TMP / "f_db"
    T.run(argv_for(fx, out, extra=["--build-only"], db=True))
    au = json.loads((out / "built.json").read_text())["audit"]
    check("F5 --db-root still works (frame_source db, no index fields)", au["frame_source"] == "db" and au["frame_index_keys_missing"] is None and au["pool_keys"] == 30)
    out = TMP / "f_idx"
    T.run(argv_for(fx, out, extra=["--build-only"]))
    au = json.loads((out / "built.json").read_text())["audit"]
    check("F5b --frame-index build: frame_source index, its sha256, 0 training keys / logs missing", au["frame_source"] == "index" and au["frame_index_sha256"] == fx["idx_sha"] and au["frame_index_keys_missing"] == 0 and au["frame_index_logs_missing"] == 0, json.dumps(au)[-220:])
    # an index lacking one training key: the build records it (gate mode) and G-DVB FAILS; a real run raises on the same audit
    d = json.loads(Path(fx["idx"]).read_text())
    lg1 = fx["incl"][0]
    t1 = BFI.shard_tokens(str(fx["store"]), lg1)[0]
    del d["logs"][lg1][t1]
    hole = TMP / "frame_index_hole.json"
    hole.write_bytes(json.dumps(d, sort_keys=True, separators=(",", ":")).encode())
    hsha = sha_file(hole)
    out = TMP / "f_hole"
    T.run(argv_for(fx, out, extra=["--build-only"], idx=hole, idx_sha=hsha))
    au = json.loads((out / "built.json").read_text())["audit"]
    check("F6 an index lacking a training key is visible in the audit (1 key missing)", au["frame_index_keys_missing"] == 1 and au["frame_index_logs_missing"] == 0, json.dumps(au)[-160:])
    st, out2 = {}, TMP / "gate_f_hole"
    P = dict(tiny_prof(fx), frame_index_sha256=hsha)
    V.run_checks(P, argv_for(fx, out2 / "run", idx=hole, idx_sha=hsha), str(HERE.parent), out2, want=["G-DVB"], emit=lambda ev: st.update({ev["check"]: ev["status"]}),
                 data={"--ckpt": {"sha256": fx["ckpt_sha"]}, "--exclude-logs": {"sha256": fx["list_sha"]}, "--include-logs": {"sha256": fx["inc_sha"]}, "--frame-index": {"sha256": hsha}})
    check("F6b G-DVB FAILS on that index", st.get("G-DVB") == "FAIL", str(st))
    # present_keys must not turn a hole into a skipped key
    fr = T.FrameReader(str(fx["frames"]), cams, 32, 64, T.FileFrameIndex(str(hole), hsha, cams))
    blocked = sorted(set(fx["logs"]) - set(fx["incl"]))
    src = T.VdtLabelSource(str(fx["store"]), blocked, **fx["pins"])
    kidx = T.KeyIndex(src, blocked)
    try:
        T.present_keys(kidx, fr, cams)
        check("F7 present_keys raises on an index hole (never skips the key)", False)
    except T.FrameIndexMiss:
        check("F7 present_keys raises on an index hole (never skips the key)", True)
    # the builder: a clean build is exit 0 with parity; a differing name is exit 3; a missing key is exit 2 and writes NO index
    dd = TMP / "meta_bad"
    shutil.copytree(fx["meta"], dd)
    m = json.loads((dd / f"{lg1}.json").read_text())
    m[t1][cams[0]] = "wrong/path.jpg"
    (dd / f"{lg1}.json").write_text(json.dumps(m))
    rc3 = BFI.build(fx["logs"], [str(dd)], str(TMP / "fi3.json"), str(TMP / "fi3_rep.json"), store=str(fx["store"]), db_root=str(fx["root"] / "db"), cams=cams, verbose=False)
    rep = json.loads((TMP / "fi3_rep.json").read_text())
    check("F8 builder: a metadata name that differs from the DB rule is exit 3 with 1 differing key of 48", rc3 == 3 and rep["parity_differ"] == 1 and rep["parity_identical"] == 47 and rep["parity_keys"] == 48,
          json.dumps({k: rep[k] for k in ("parity_keys", "parity_identical", "parity_differ")}))
    del m[t1]
    (dd / f"{lg1}.json").write_text(json.dumps(m))
    rc2 = BFI.build(fx["logs"], [str(dd)], str(TMP / "fi2.json"), str(TMP / "fi2_rep.json"), store=str(fx["store"]), db_root=str(fx["root"] / "db"), cams=cams, verbose=False)
    check("F9 builder: a store key missing from the metadata is exit 2 and NO index is written", rc2 == 2 and not (TMP / "fi2.json").exists(), f"rc {rc2}")
    rc_ok = json.loads((fx["root"] / "frame_index_report.json").read_text())
    check("F10 builder (clean): exit 0, 48 keys, 48 identical to the DB rule, index sha256 recorded", rc_ok["parity_ok"] and rc_ok["parity_identical"] == 48 and rc_ok["index_sha256"] == fx["idx_sha"] and rc_ok["db_logs"] == 8, json.dumps(rc_ok)[:200])
    check("F11 gate wiring: frame_index is a data flag, frame_index_sha256 is built, the registered profiles name --frame-index(-sha256) and NOT --db-root",
          V.DVB["frame_index"] == "data" and V.DVB["frame_index_sha256"] == "built" and "--frame-index" in V.DATA_FLAGS
          and all("--frame-index" in p["required_flags"] and "--frame-index-sha256" in p["required_flags"] and "--db-root" not in p["required_flags"] for p in V.profiles().values()))


def main():
    import vdt_frame_cost  # noqa: F401  (the tool under test R2)
    fx = make_fixture(TMP)
    for fn in (t_recipe_and_sampler, t_ctx_and_probe, t_run_paths, t_include, t_frame_index, t_epochs, t_refusals_and_profiles, t_gate):
        try:
            fn(fx)
        except Exception as e:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            check(fn.__name__ + " raised", False, f"{type(e).__name__}: {e}")
    shutil.rmtree(TMP, ignore_errors=True)
    bad = [n for n, ok, _ in RESULTS if not ok]
    print(f"{len(RESULTS) - len(bad)}/{len(RESULTS)} checks passed")
    if bad:
        print("FAILED:", bad)
        return 1
    print("ZZVDT_PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
