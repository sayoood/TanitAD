#!/usr/bin/env python3
"""Tests for ssp_relabel_real.py on small synthetic fixtures (fake labeller, no navsim).  Plain runner:  python -I test_ssp_relabel_real.py   (pytest also collects the test_* functions).
Scratch dirs go under C:/Users/Admin/ss_label/relabel_smoke/tests/<uuid> and are left in place (agents never delete)."""
from __future__ import annotations

import csv
import json
import sys
import uuid
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import ssp_relabel_real as R  # noqa: E402

BASE = Path("C:/Users/Admin/ss_label/relabel_smoke/tests")
LOGS = ["logA", "logB", "logC"]
NPER = 20                                                     # 60 tokens: enough for the 39-unlabelled arm
EXTRA = 2                                                     # npz slots that are NOT in the index (untouched by the writer)


def scratch():
    d = BASE / uuid.uuid4().hex[:10]
    d.mkdir(parents=True)
    return d


def make_pool(d: Path):
    rng = np.random.default_rng(0)
    (d / "pool").mkdir()
    rows = []
    for lg in LOGS:
        n = NPER + EXTRA
        toks = np.array([f"{lg}_t{i:02d}" for i in range(n)])
        a = {"log": np.array(lg), "meta": np.array("m"), "split": np.array("train"), "token": toks, "pick": rng.integers(0, 64, n),
             "logits": rng.normal(size=(n, 64, 6)).astype(np.float32), "props": rng.normal(size=(n, 64, 20, 3)).astype(np.float32),
             "props8": rng.normal(size=(n, 64, 8, 3)).astype(np.float32), "s": rng.normal(size=(n, 64, 256)).astype(np.float32)}
        for k in R.LAB6:
            a["tr_" + k] = rng.integers(0, 2, (n, 64)).astype(np.float32) if k != "ep" else rng.random((n, 64)).astype(np.float32)
        a["tr_pdms"] = R.pdms_formula(a["tr_nc"], a["tr_dac"], a["tr_ep"], a["tr_ttc"], a["tr_c"])
        f = d / "pool" / f"{lg}.npz"
        np.savez(f, **a)
        sha = R.sha256_file(f)
        for i in range(NPER):
            rows.append({"token": toks[i], "log": lg, "split": "train", "file": str(f).replace("\\", "/"), "sha256": sha, "src": "x150", "fold": "0", "oos": "0", "frames": "a|b"})
    idx = d / "index_l2.csv"
    with open(idx, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    return idx


class Fake:
    """Injected route: log loader, window, props8, labeller, cache loader.  `none_for` = tokens whose label fails."""

    def __init__(self, none_for=()):
        self.none_for, self.calls = set(none_for), 0

    def loader(self, lg):
        return [{"token": f"{lg}_t{i:02d}"} for i in range(NPER + EXTRA)]

    def window(self, frames, token):
        return [{"token": token}]

    def props8(self, p):
        return np.asarray(p[:, :1, :1].sum(), np.float64) + np.zeros(1)         # any deterministic function of the cached proposals

    def labeller(self, window, props8):
        self.calls += 1
        t = window[0]["token"]
        if t in self.none_for:
            return None, {"error": "fake failure"}
        r = np.random.default_rng(int.from_bytes(t.encode(), "little") % (2**32))
        return {"nc": r.integers(0, 3, 64) / 2.0, "dac": r.integers(0, 2, 64).astype(float), "ddc": r.integers(0, 3, 64) / 2.0, "c": r.integers(0, 2, 64).astype(float),
                "ep": r.random(64), "ttc": r.integers(0, 2, 64).astype(float)}, {}


def load_cached(rows, verify):
    z = {}
    props = np.zeros((len(rows), 64, 20, 3), np.float32)
    for i, r in enumerate(rows):
        zz = z.setdefault(r["file"], np.load(r["file"], allow_pickle=False))
        j = list(zz["token"].astype(str)).index(r["token"])
        props[i] = zz["props"][j]
    return props, None


def do_label(idx, out, fk, **kw):
    return R.run_label(idx, "unused", out.parent / "work", out, labeller=fk.labeller, props8_fn=fk.props8, loader=fk.loader, window_fn=fk.window, load_cached_fn=load_cached, **kw)


def ref_files(d: Path, relabel_dir: Path, tokens):
    """The 'labelid_arrays.npz' + 'report.json' stand-ins: new_<k> = the chunk values as float64."""
    ch = R._load_chunks(relabel_dir)
    arrs = {"new_" + k: np.stack([ch[t][k] for t in tokens]).astype(np.float64) for k in R.LAB6}
    np.savez(d / "ref.npz", **arrs)
    (d / "ref.json").write_text(json.dumps({"tokens": list(tokens)}), encoding="utf-8")
    return d / "ref.npz", d / "ref.json"


def pipeline(none_for=(), hook=None, ref_eps=0.0):
    d = scratch()
    idx = make_pool(d)
    out = d / "chunks"
    do_label(idx, out, Fake(none_for))
    md = d / "md"
    R.write_md(idx, out, md, writer_hook=hook)
    tokens = [f"{lg}_t{i:02d}" for lg in LOGS for i in (0, 5, 9)]
    tokens = [t for t in tokens if t not in set(none_for)]
    ra, rt = ref_files(d, out, tokens)
    if ref_eps:                                                    # (b): one reference value off by ref_eps
        z = dict(np.load(ra))
        z["new_ep"] = z["new_ep"].copy()
        z["new_ep"][0, 0] = 0.5 + ref_eps if abs(z["new_ep"][0, 0] - 0.5) > 1e-3 else 0.25
        np.savez(ra, **z)
        ch = R._load_chunks(out)
        # make the chunk-derived value exactly 0.5 so that the 1e-7 offset is the only difference
        arrs = dict(np.load(out / f"relabel_{LOGS[0]}.npz"))
        j = list(arrs["token"].astype(str)).index(tokens[0])
        arrs["tr_ep"][j, 0] = np.float32(0.5)
        np.savez(out / f"relabel_{LOGS[0]}.npz", **arrs)
        R.write_md(idx, out, md)
        del ch
    return idx, md / "index_l2md.csv", ra, rt, d


def test_writer_changes_only_tr_and_recomputes_pdms():
    idx, md, ra, rt, d = pipeline()
    rep = R.check_md(idx, md, ra, rt, d / "rep.json")
    assert rep["SCOPE"]["pass"] and rep["COVER"]["pass"] and rep["R425"]["pass"] and rep["pass_all"], rep
    assert rep["COVER"]["n_unlabelled"] == 0 and rep["R425"]["n_tokens"] == 9
    zp = np.load(d / "pool" / "logA.npz")
    zm = np.load(d / "md" / "out" / "logA.npz")
    assert np.array_equal(zp["logits"], zm["logits"]) and np.array_equal(zp["s"], zm["s"])
    assert not np.array_equal(zp["tr_ep"][:NPER], zm["tr_ep"][:NPER])                 # relabelled
    assert np.array_equal(zp["tr_ep"][NPER:], zm["tr_ep"][NPER:])                     # non-index slots untouched
    assert rep["deviation_vs_index_l2_reported_not_deciding"]["ep"]["n_proposals"] == 60 * 64
    # the sealed sha convention the Pool expects
    side = (d / "md" / "index_l2md.sha256").read_text().split()[0]
    assert side == R.sha256_file(md)


def test_red_a_writer_perturbs_a_logit_scope_fails():
    def hook(arrs):
        arrs["logits"] = arrs["logits"].copy()
        arrs["logits"][0, 0, 0] += np.float32(1e-3)
    idx, md, ra, rt, d = pipeline(hook=hook)
    rep = R.check_md(idx, md, ra, rt)
    assert not rep["SCOPE"]["pass"] and any("logits" in p for p in rep["SCOPE"]["problems"]) and not rep["pass_all"], rep["SCOPE"]


def test_red_b_one_value_off_1e7_fails_425():
    idx, md, ra, rt, d = pipeline(ref_eps=1e-7)
    rep = R.check_md(idx, md, ra, rt)
    assert rep["SCOPE"]["pass"] and not rep["R425"]["pass"] and rep["R425"]["n_mismatch"] == 1, rep["R425"]


def test_red_c_39_unlabelled_fails_cover_but_38_passes():
    toks = [f"{lg}_t{i:02d}" for lg in LOGS for i in range(NPER)]
    keep = {f"{lg}_t{i:02d}" for lg in LOGS for i in (0, 5, 9)}
    cand = [t for t in toks if t not in keep]
    idx, md, ra, rt, d = pipeline(none_for=cand[:39])
    rep = R.check_md(idx, md, ra, rt)
    assert rep["COVER"]["n_unlabelled"] == 39 and not rep["COVER"]["pass"] and not rep["pass_all"]
    assert rep["SCOPE"]["pass"], rep["SCOPE"]                                           # unlabelled tokens keep their DB-route labels: scope still holds
    idx, md, ra, rt, d = pipeline(none_for=cand[:38])
    rep = R.check_md(idx, md, ra, rt)
    assert rep["COVER"]["n_unlabelled"] == 38 and rep["COVER"]["pass"] and rep["pass_all"]


def test_resumable_existing_chunk_is_skipped():
    d = scratch()
    idx = make_pool(d)
    out = d / "chunks"
    f1 = Fake()
    do_label(idx, out, f1)
    assert f1.calls == 3 * NPER
    f2 = Fake()
    rep = do_label(idx, out, f2)
    assert f2.calls == 0 and len(rep["skipped_existing"]) == 3
    # a partial (--tokens) chunk must NOT make the log look finished
    d2 = scratch()
    idx2 = make_pool(d2)
    f3 = Fake()
    do_label(idx2, d2 / "chunks", f3, tokens=[f"logA_t00"])
    assert not R.chunk_done(d2 / "chunks", "logA")
    f4 = Fake()
    do_label(idx2, d2 / "chunks", f4)
    assert f4.calls == 3 * NPER


def test_shard_partition_covers_each_log_once():
    logs = [f"log{i:03d}" for i in range(107)]
    for n in (1, 2, 3, 5):
        got = [lg for i in range(n) for lg in R.shard_logs(logs, i, n)]
        assert sorted(got) == sorted(logs) and len(got) == len(set(got))
    d = scratch()
    idx = make_pool(d)
    seen = []
    for i in range(2):
        f = Fake()
        rep = do_label(idx, d / f"c{i}", f, shard=(i, 2))
        seen += [r["log"] for r in rep["reports"]]
    assert sorted(seen) == sorted(LOGS)


def test_failure_is_listed_not_dropped():
    d = scratch()
    idx = make_pool(d)
    out = d / "chunks"
    do_label(idx, out, Fake(none_for=["logA_t03"]))
    rep = json.loads((out / "relabel_logA.report.json").read_text())
    assert rep["n_failed"] == 1 and rep["failures"][0]["token"] == "logA_t03" and rep["n_tokens"] == NPER
    z = np.load(out / "relabel_logA.npz")
    assert len(z["token"]) == NPER and int(z["ok"].sum()) == NPER - 1


if __name__ == "__main__":
    fails = 0
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print("PASS", name)
            except Exception as e:  # noqa: BLE001
                fails += 1
                import traceback
                traceback.print_exc()
                print("FAIL", name, repr(e)[:300])
    print("ZZRELABEL_TESTS", "FAIL" if fails else "PASS", fails)
    sys.exit(1 if fails else 0)
