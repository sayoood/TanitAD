"""add176_core.py -- card ADD176 (PREREG_V8F_PROOF_ADD176.md, sha256 61398d31...): pure helpers shared by the pod pipeline, the controls and the tests.

Nothing here needs a GPU or the network. Torch is imported lazily so the planning / argv / gate helpers import on any python.

  manifest + planning : read_manifest, part_of, sample_clips, plan_blocks
  INT cache           : make_int_clip, write_int_clip, int_manifest  (the cache_union clip with ONLY pool4x10 replaced)
  c1 / c1b            : compare_fp8, Agg
  c5                  : field_digests, c5_check_clip, c5_check_all
  argv                : argv_for_int  (CTL_s<b>.argv.json with only --cache-dir and --out changed, asserted)
"""
import hashlib, json, os, sys, time
sys.dont_write_bytecode = True

REPLACED = ("pool4x10",)
CTL_FLAGS_CHANGED = ("--cache-dir", "--out")
ROOT_POD = "/workspace/v8proof"
BLOCK = 300


def stamp():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def sha256_file(p, chunk=1 << 22):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def md5_file(p, chunk=1 << 22):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


# ------------------------------------------------------------------------------------------------ manifest and planning
def read_manifest(path):
    return [json.loads(x) for x in open(path, encoding="utf-8") if x.strip()]


def part_of(row):
    """'corpus' (the 4,512 corpus clips, tokens built outside the pod) or '10k' (the datascale clips, tokens built on a pod GPU before this one)."""
    return row["repack"]["part"]


def sample_clips(rows, part, n):
    """The n clips of ``part`` with the smallest sha256(clip id): deterministic, no RNG, independent of manifest order."""
    c = sorted((r["clip"] for r in rows if part_of(r) == part), key=lambda x: hashlib.sha256(x.encode()).hexdigest())
    return c[:n]


def plan_blocks(clips, size=BLOCK, key=None):
    """Blocks of <= ``size`` clips. ``key(clip)`` (e.g. the NVIDIA chunk) groups clips that share a remote zip into the same block; ties by clip id. Pure function."""
    order = sorted(clips, key=lambda c: ((key(c) if key else 0), c))
    return [order[i:i + size] for i in range(0, len(order), size)]


def block_name(i):
    return f"block_{i:04d}"


# ------------------------------------------------------------------------------------------------ digests, INT clips
def tensor_digest(t):
    """sha256 over dtype, shape and the raw bytes (fp8 viewed as uint8 so it hashes without a conversion)."""
    import torch
    t = t.detach().cpu().contiguous()
    h = hashlib.sha256()
    h.update(str(t.dtype).encode()); h.update(str(tuple(t.shape)).encode())
    h.update(t.view(torch.uint8).numpy().tobytes() if t.numel() else b"")
    return h.hexdigest()


def field_digests(d):
    """{field: digest} for a loaded clip dict: tensors by tensor_digest, anything else by sha256 of its json / repr."""
    import torch
    out = {}
    for k, v in d.items():
        if torch.is_tensor(v):
            out[k] = "T:" + tensor_digest(v)
        else:
            try:
                s = json.dumps(v, sort_keys=True, default=str)
            except TypeError:
                s = repr(v)
            out[k] = "J:" + hashlib.sha256(s.encode()).hexdigest()
    return out


def load_clip(p):
    import torch
    return torch.load(p, map_location="cpu", weights_only=True)


def make_int_clip(src, new_pool):
    """src: the cache_union clip dict. Returns a NEW dict identical in every field but ``pool4x10``; the new tensor must have the old one's dtype and shape."""
    old = src["pool4x10"]
    if new_pool.dtype != old.dtype or tuple(new_pool.shape) != tuple(old.shape):
        raise ValueError(f"pool4x10 must keep dtype/shape: {old.dtype}{tuple(old.shape)} -> {new_pool.dtype}{tuple(new_pool.shape)}")
    d = dict(src)
    d["pool4x10"] = new_pool.contiguous()
    return d


def write_int_clip(src_path, dst_path, new_pool):
    """cache_union clip file -> INT clip file with only pool4x10 replaced (tmp + rename). Returns {'bytes','md5','sha256'} of the written file."""
    import torch
    d = make_int_clip(load_clip(src_path), new_pool)
    os.makedirs(os.path.dirname(dst_path), exist_ok=True)
    tmp = dst_path + ".part"
    torch.save(d, tmp)
    os.replace(tmp, dst_path)
    return {"bytes": os.path.getsize(dst_path), "md5": md5_file(dst_path), "sha256": sha256_file(dst_path)}


def int_manifest(rows, written, info):
    """The INT manifest: cache_union's rows in the same order with the same clips, shapes and fields; ONLY ``md5`` and ``bytes`` (the INT FILE's own) change, and one
    ``int`` record names the encoder and the cache_union row it came from. ``written``: {clip: {'md5','bytes'}}. A clip not in ``written`` is an error."""
    out = []
    for r in rows:
        w = written.get(r["clip"])
        if w is None:
            raise KeyError(f"clip {r['clip']} has no INT file")
        n = dict(r)
        n["int"] = {"encoder": info["encoder"], "lora_sha256": info["lora_sha256"], "src_md5": r["md5"], "src_bytes": r["bytes"], "card": "ADD176"}
        n["md5"], n["bytes"] = w["md5"], w["bytes"]
        out.append(n)
    return out


def c5_check_clip(src_path, dst_path):
    """c5: every field but pool4x10 byte-identical (digest over dtype+shape+bytes), same key set, pool4x10 same dtype/shape."""
    a, b = load_clip(src_path), load_clip(dst_path)
    da, db = field_digests(a), field_digests(b)
    problems = []
    if set(da) != set(db):
        problems.append(f"key sets differ: {sorted(set(da) ^ set(db))}")
    diff = sorted(k for k in set(da) & set(db) if da[k] != db[k])
    bad = [k for k in diff if k not in REPLACED]
    if bad:
        problems.append(f"fields changed besides pool4x10: {bad}")
    for k in REPLACED:
        if k in a and k in b and (a[k].dtype != b[k].dtype or tuple(a[k].shape) != tuple(b[k].shape)):
            problems.append(f"{k} dtype/shape changed")
    return {"ok": not problems, "differing": diff, "problems": problems, "src_sha256": sha256_file(src_path), "dst_sha256": sha256_file(dst_path)}


def c5_check_all(src_dir, dst_dir, clips):
    """c5 over a clip list. Returns {'n','ok','failed':[...],'pool_unchanged':[clips whose pool4x10 equals the cache's]} -- the last one is information (E0 as INT would be all of them)."""
    res = {"n": 0, "ok": True, "failed": [], "pool_unchanged": []}
    for c in clips:
        r = c5_check_clip(f"{src_dir}/{c}.pt", f"{dst_dir}/{c}.pt")
        res["n"] += 1
        if not r["ok"]:
            res["ok"] = False; res["failed"].append({"clip": c, "problems": r["problems"]})
        if "pool4x10" not in r["differing"]:
            res["pool_unchanged"].append(c)
    return res


def c5_manifest_check(src_manifest, dst_manifest):
    """The INT manifest keeps cache_union's clip list, order, n_frames, shapes and grids; only md5/bytes/int may differ."""
    a, b = read_manifest(src_manifest), read_manifest(dst_manifest)
    problems = []
    if [r["clip"] for r in a] != [r["clip"] for r in b]:
        problems.append("clip list or order differs")
    else:
        for x, y in zip(a, b):
            diff = sorted(k for k in set(x) | set(y) if x.get(k) != y.get(k))
            if set(diff) - {"md5", "bytes", "int"}:
                problems.append(f"{x['clip']}: fields differ {sorted(set(diff) - {'md5', 'bytes', 'int'})}")
                break
    return {"ok": not problems, "problems": problems, "n": len(a)}


# ------------------------------------------------------------------------------------------------ c1 / c1b comparison
class Agg:
    """Streaming fp8 comparison (values widened to float): rows, max abs, rel-L2, fraction of unequal values, fraction of clips that are not exactly equal."""

    def __init__(self):
        self.n = 0; self.mx = 0.0; self.sd = 0.0; self.sr = 0.0; self.neq = 0; self.tot = 0; self.clips = 0; self.clips_unequal = 0

    def add(self, mine, ref):
        import numpy as np
        a = mine.float().numpy().astype(np.float64); b = ref.float().numpy().astype(np.float64)
        d = a - b
        ne = int((a != b).sum())
        self.n += a.shape[0]; self.mx = max(self.mx, float(np.abs(d).max()) if d.size else 0.0)
        self.sd += float((d ** 2).sum()); self.sr += float((b ** 2).sum()); self.neq += ne; self.tot += a.size
        self.clips += 1; self.clips_unequal += int(ne > 0)

    def stats(self):
        return {"clips": self.clips, "clips_unequal": self.clips_unequal, "rows": self.n, "max_abs": self.mx,
                "rel_l2": (self.sd ** 0.5) / (self.sr ** 0.5) if self.sr > 0 else float("inf"),
                "unequal_fraction": self.neq / max(self.tot, 1), "exact": self.neq == 0}


def c1_verdict(by_part):
    """c1 bar: max abs 0.0 on every source. {'corpus': stats, '10k': stats} -> {'PASS': bool, 'stop_before_gpu_stage': bool, 'per_source': ...}."""
    ok = all(s["exact"] for s in by_part.values()) and bool(by_part)
    return {"PASS": ok, "stop_before_gpu_stage": not ok, "per_source": by_part}


# ------------------------------------------------------------------------------------------------ argv
def argv_for_int(ctl, cache_dir, out):
    """ctl: the loaded CTL_s<b>.argv.json ({'run','source','argv'}). Returns the INT dict: the same argv token for token with only the values after --cache-dir and --out
    replaced; asserts exactly those two positions differ, and that each flag occurs once."""
    t = list(ctl["argv"]); n = list(t)
    for flag, val in (("--cache-dir", cache_dir), ("--out", out)):
        if t.count(flag) != 1:
            raise ValueError(f"{flag} occurs {t.count(flag)} times in the CTL argv")
        n[t.index(flag) + 1] = val
    changed = [i for i in range(len(t)) if t[i] != n[i]]
    allowed = {t.index(f) + 1 for f in CTL_FLAGS_CHANGED}
    assert set(changed) <= allowed and len(n) == len(t), "argv_for_int changed a token besides --cache-dir / --out"
    run = ctl["run"].replace("CTLb", "INTb").replace("CTL", "INT")
    return {"run": run, "source": ctl["run"], "argv": n}


def argv_sha256(argv):
    return hashlib.sha256(" ".join(argv).encode()).hexdigest()


# ================================================================================================ AM1 (PREREG_V8F_PROOF_ADD176_AM1.md): the CTLr arm and the full stage
ARMS = {"INT": {"encoder": "E1_s0", "cache": "cache_int"}, "CTLr": {"encoder": "E0", "cache": "cache_ctlr"}}
RUN_ORDER = ("INT_s0", "CTLr_s0", "INT_s1", "CTLr_s1")
GPU_STOP_H, GPU_HARD_H, DISK_MIN_GB = 18.5, 40.0, 40.0
C1B_REF_SHA = {"MID": "4bda5ec8d9a6de3a07fd13a6fd3506d341b379403d5ec9cc0242d8246fefb15c", "FAR": "06a1daa80acfe6ab8858e71ccfb1b3092479891f0f9dbb04e1b30078d9e3d273"}
TRAIN_GPU_S_EST = 1020.0                                        # one 3,000-step fine-tune, ESTIMATED from the smoke's rate (add176_project.py)


def argv_for_arm(ctl, cache_dir, out, arm):
    """AM1 section 2: ctl = the loaded CTL_s<b>.argv.json. Returns the arm's argv dict (arm INT or CTLr): token for token the control's, only the values after --cache-dir and --out replaced
    (asserted). Run names: CTL_s0 -> INT_s0 / CTLr_s0; CTLb is not an arm of this card."""
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm}")
    if "CTLb" in ctl["run"]:
        raise ValueError("CTLb is the floor arm, not a source argv")
    t = list(ctl["argv"]); n = list(t)
    for flag, val in (("--cache-dir", cache_dir), ("--out", out)):
        if t.count(flag) != 1:
            raise ValueError(f"{flag} occurs {t.count(flag)} times in the CTL argv")
        n[t.index(flag) + 1] = val
    changed = [i for i in range(len(t)) if t[i] != n[i]]
    allowed = {t.index(f) + 1 for f in CTL_FLAGS_CHANGED}
    assert set(changed) <= allowed and len(n) == len(t), "argv_for_arm changed a token besides --cache-dir / --out"
    return {"run": ctl["run"].replace("CTL", arm, 1), "source": ctl["run"], "argv": n}


def plan_full(all_clips, smoke, c1b, size=BLOCK, key=None):
    """AM1 section 2 / block 0: the head block carries the smoke clips and the c1b read clips that are in the training clip list (encoded as ordinary clips);
    the c1b clips that are NOT in it are built only (``extra``). The other clips follow in blocks of <= size (plan_blocks). Pure function.
    Returns {'head': [clips], 'extra': [clips], 'rest': [[clips]...]}."""
    allset = set(all_clips)
    head = sorted((set(smoke) | set(c1b)) & allset, key=lambda c: ((key(c) if key else 0), c))
    extra = sorted(set(c1b) - allset)
    rest = plan_blocks([c for c in all_clips if c not in set(head)], size, key=key)
    return {"head": head, "extra": extra, "rest": rest}


def disk_gate(free_bytes, min_gb=DISK_MIN_GB):
    """AM1 section 5: STOP if the pod's free disk is under 40 GB before a block. -> (ok, reason)."""
    ok = free_bytes >= min_gb * 1e9
    return ok, ("" if ok else f"free disk {free_bytes / 1e9:.1f} GB < {min_gb} GB")


def gpu_gate(realised_s, projected_s, stop_h=GPU_STOP_H, hard_h=GPU_HARD_H):
    """AM1 section 5: STOP if realised + projected pod GPU exceeds 18.5 GPU-h (1.3 x 14.2) or 40 GPU-h. -> (ok, reason, total_h)."""
    tot = (realised_s + projected_s) / 3600.0
    if tot > hard_h:
        return False, f"realised + projected GPU {tot:.2f} h > {hard_h} h", tot
    if tot > stop_h:
        return False, f"realised + projected GPU {tot:.2f} h > {stop_h} h", tot
    return True, "", tot


def project_gpu_s(enc_gpu_s, enc_clips, clips_left, runs_left, train_s=TRAIN_GPU_S_EST, prior_s_per_clip=(2 * 6.5 * 3600 / 14512)):
    """Projected GPU seconds still to come: the measured encode rate (GPU seconds held per clip encoded, both encoders, load overhead included; the card's smoke rate before any
    block is done) times the clips left, plus the fine-tunes left. Linear, ESTIMATED."""
    rate = (enc_gpu_s / enc_clips) if enc_clips > 0 else prior_s_per_clip
    return rate * clips_left + runs_left * train_s


def c5_pair_check(man_a, man_b):
    """AM1 section 4 (c5): two arms' manifests hold the same clip list, order and n_frames (and every field but md5 / bytes / int)."""
    a, b = read_manifest(man_a), read_manifest(man_b)
    pr = []
    if [r["clip"] for r in a] != [r["clip"] for r in b]:
        pr.append("clip list or order differs")
    else:
        for x, y in zip(a, b):
            if x.get("n_frames") != y.get("n_frames"):
                pr.append(f"{x['clip']}: n_frames {x.get('n_frames')} vs {y.get('n_frames')}"); break
            d = {k for k in set(x) | set(y) if x.get(k) != y.get(k)} - {"md5", "bytes", "int"}
            if d:
                pr.append(f"{x['clip']}: fields differ {sorted(d)}"); break
    return {"ok": not pr, "problems": pr, "n": len(a)}


def c1r_check(ledger_new, ledger_smoke, clips):
    """AM1 section 4 (c1r): CTLr's E0 tokens of the smoke clips equal the smoke's E0 tokens. The smoke kept no token file for E0 (its c1 mode writes none), only each clip's comparison with
    cache_union (rows, max abs, rel-L2 and unequal fraction, float64 sums over the same values). Identical tokens give identical comparison records, so the check is: for every smoke clip the
    full record is equal to the last digit. -> {'ok','n','mismatch':[clips]}; a clip missing from either ledger counts as a mismatch."""
    def load(p):
        d = {}
        for x in open(p, encoding="utf-8"):
            if x.strip():
                r = json.loads(x)
                if r.get("status") == "OK":
                    d[r["clip"]] = r["cmp"]
        return d
    a, b = load(ledger_new), load(ledger_smoke)
    bad = [c for c in clips if c not in a or c not in b or a[c] != b[c]]
    return {"ok": not bad and len(clips) > 0, "n": len(clips), "mismatch": bad}


def c7_check(sc, rh_sha256):
    """AM1 section 4 (c7) on a run's selfcheck.json dict: the step-0 weights are RH's (the init checkpoint's sha256 equals RH's file, applied, 0 tensors mismatching after the load); the loss
    terms are finite; the adapter that reads the tokens has a non-zero gradient; the zero control (a frozen parameter) reads exactly 0.0; no dead parameter. -> list of problems (empty = PASS)."""
    import math
    pr = []
    ic = (sc.get("levers") or {}).get("init_ckpt") or {}
    if ic.get("sha256") != rh_sha256:
        pr.append(f"init checkpoint sha256 {str(ic.get('sha256'))[:12]} != RH {str(rh_sha256)[:12]}")
    if ic.get("applied") is not True or ic.get("skipped") is not None or ic.get("n_mismatch_after_load") != 0:
        pr.append(f"init checkpoint not applied bit for bit: {ic}")
    lv = sc.get("live") or {}
    terms = lv.get("terms") or {}
    if not lv.get("pass") or not terms or lv.get("missing_terms"):
        pr.append("live probe: not PASS, no terms or missing terms")
    bad = [k for k, v in terms.items() if not (isinstance(v, (int, float)) and math.isfinite(v))]
    if bad:
        pr.append(f"loss terms not finite: {bad}")
    ga = (lv.get("groups_grad") or {}).get("adapter")
    if not (isinstance(ga, (int, float)) and math.isfinite(ga) and ga > 0):
        pr.append(f"adapter gradient not non-zero: {ga}")
    if lv.get("control_prior_grad_sum") != 0.0:
        pr.append(f"zero control (frozen prior gradient) reads {lv.get('control_prior_grad_sum')}, not 0.0")
    if lv.get("dead_params"):
        pr.append(f"dead parameters: {lv.get('dead_params')[:3]}")
    return pr
