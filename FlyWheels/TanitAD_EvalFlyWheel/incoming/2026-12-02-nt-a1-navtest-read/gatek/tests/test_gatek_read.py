"""gatek_read on SYNTHETIC per-token CSVs (nothing here is a measurement of any model).  Every row of the PREREG sec. 4 table is a known-value case,
each control has a deliberate-regression arm that must turn the read into STOPPED_CONTROL_FAILED (no outcome), and the sign / separation rules are
pinned: D_k = k - 1; separated needs log AND drive, at BOTH seeds, same side.  Run the WHOLE file."""
import copy
import gzip
import json
import os
import sys

import numpy as np
import pandas as pd
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.join(os.path.dirname(HERE), "code")
EXT = os.path.join(HERE, "_ref", "ext")
sys.path.insert(0, CODE)
import gate_scale as GS  # noqa: E402
import gatek_read as GR  # noqa: E402

X2 = os.path.join(EXT, "x2_read.py")
BARS8 = os.path.join(EXT, "navsim_bars8.py")
CI = os.path.join(HERE, "_ref", "taniteval", "adapters", "navsim_ci.py")
N_LOG, PER_LOG = 16, 20
GATES4 = [0.0742, -0.0507, -0.0238, 0.0561]
KS = {"0p5": 0.5, "2": 2.0, "4": 4.0}


def _log(i):
    return f"2021.05.{10 + i:02d}.10.00.00_veh-35_{i:05d}_{i + 1:05d}"


def _toks():
    return [(f"t{i:02d}_{j:02d}", _log(i)) for i in range(N_LOG) for j in range(PER_LOG)]


def _write_inputs(path, toks):
    doc = {"tokens": {t: {"log_name": lg, "map_name": "sg-one-north",
                          "ego_statuses": [{"ego_velocity": [5.0, 0.0], "driving_command": [1, 0, 0, 0]}],
                          "human_future_poses": [[1.0, 0.0, 0.0], [2.0, 0.0, 0.0]], "cv_poses": [[1.0, 0.0, 0.0], [2.0, 0.0, 0.0]]}
                     for t, lg in toks}}
    with gzip.open(path, "wt", encoding="utf-8") as f:
        json.dump(doc, f)


def _write_csv(path, toks, v, counts_status="PASS"):
    """NC = DAC = 1 and TTC = EP = C = x  =>  PDMS = x."""
    rows = [{"token": t, "valid": True, "no_at_fault_collisions": 1.0, "drivable_area_compliance": 1.0, "ego_progress": float(x),
             "time_to_collision_within_bound": float(x), "comfort": float(x), "driving_direction_compliance": 1.0, "score": float(x)}
            for (t, _), x in zip(toks, v)]
    df = pd.DataFrame(rows)
    avg = {c: df[c].mean() for c in df.columns if c not in ("token", "valid")} | {"token": "average", "valid": True}
    pd.concat([df, pd.DataFrame([avg])], ignore_index=True).to_csv(path, index=False)
    json.dump({"status": counts_status, "log_failed": 0, "C3_missing": 0, "C3_unexpected": 0}, open(path[:-4] + ".counts.json", "w"))
    return path


def _base(n):
    return 0.75 + np.random.default_rng(0).uniform(-0.12, 0.12, n)


def _arm(toks, target, seed, off=None, noise=0.01):
    v = _base(len(toks)) + np.random.default_rng(seed).normal(0, noise, len(toks))
    if off is not None:
        v = v + np.array([off[int(lg.split("_")[-2])] for _, lg in toks])
    return v + (target / 100.0 - v.mean())


def _record(k, md5=GR.A1_EMA_MD5, rc=0):
    before = {f"core.decoder.layers.{i}.bev_wp.gate": [g] for i, g in enumerate(GATES4)}
    after = GS.expected_after(before, k)
    return {"mode": "scale", "k": k, "n_gates": 4, "gates_before": before, "gates_after": after, "gates_at_end": copy.deepcopy(after),
            "dtypes": {n: "torch.float32" for n in before}, "ckpt": "/x/ckpt_ema_12478.pt", "n_loads": 1, "all_loads_identical": True,
            "expect_layers": 4, "rc": rc, "bridge_argv": ["--ckpt", "/x/c.pt", "--ckpt-md5", md5, "--out", "o"], "tool": "gate_scale.py"}


class World:
    def __init__(self, tmp):
        self.tmp, self.toks = str(tmp), _toks()
        self.inputs = os.path.join(self.tmp, "inputs.json.gz")
        _write_inputs(self.inputs, self.toks)
        self.sample = os.path.join(self.tmp, "sample.json")
        json.dump({"tokens": [t for t, _ in self.toks]}, open(self.sample, "w"))
        self.id_ok = self._id("id.json", True, 0.0, False)
        self.id_mut = self._id("idm.json", False, 0.05, True)
        self.id_vis = self._id("idv.json", False, 0.3, False)

    def _id(self, name, ok, worst, mutate):
        p = os.path.join(self.tmp, name)
        json.dump({"PASS": ok, "n_new": 20, "n_missing_in_banked": 0, "max_abs_delta": worst, "n_bit_identical": 20 if ok else 19, "tol": 0,
                   "mutate": mutate}, open(p, "w"))
        return p

    def args(self, D, out, *, sd=(0.1, -0.1), recs=None, off=None, noise=0.01, extra=()):
        """D = {'0p5': d, '2': d, '4': d}: each arm's PDMS target (x100) = 75 + D[k] (+- sd per seed); k = 1 is 75."""
        a = ["--x2read", X2, "--inputs", self.inputs, "--sample", self.sample, "--expect-n", str(len(self.toks)), "--bars8-path", BARS8,
             "--ci-path", CI, "--g2-identity", self.id_ok, "--g2-mutate", self.id_mut, "--g2-visible", self.id_vis, "--out", out]
        for si, s in enumerate(("s0", "s1")):
            a += [f"--k1-{s}", _write_csv(os.path.join(self.tmp, f"k1{s}.csv"), self.toks, _arm(self.toks, 75.0 + sd[si], 10 + si))]
            for tag in KS:
                o = off.get(tag) if off else None
                a += [f"--k{tag}-{s}", _write_csv(os.path.join(self.tmp, f"k{tag}{s}.csv"), self.toks,
                                                  _arm(self.toks, 75.0 + sd[si] + D[tag], 30 + si, o, noise))]
        for tag, k in KS.items():
            p = os.path.join(self.tmp, f"rec_{tag}.json")
            json.dump((recs or {}).get(tag, _record(k)), open(p, "w"))
            a += [f"--rec-k{tag}", p]
        return a + list(extra)


def run(w, D, name, **kw):
    out = os.path.join(w.tmp, name + ".json")
    rc = GR.main(w.args(D, out, **kw))
    return rc, json.load(open(out, encoding="utf-8"))


@pytest.fixture(scope="module")
def tmpm(tmp_path_factory):
    return tmp_path_factory.mktemp("gk")


def _w(tmpm, name):
    d = tmpm / name
    d.mkdir()
    return World(d)


# ---- the outcome table, as a pure function --------------------------------------------------------------------------------------------
def _arms(d05, d2, d4, sep=(False, False, False), neg=(False, False, False)):
    return {0.5: {"D": d05, "sep_pos": sep[0], "sep_neg": neg[0]}, 2.0: {"D": d2, "sep_pos": sep[1], "sep_neg": neg[1]},
            4.0: {"D": d4, "sep_pos": sep[2], "sep_neg": neg[2]}}


@pytest.mark.parametrize("arms,T,want,best", [
    (_arms(-1, 2.0, 0.1, sep=(0, 1, 0)), 0.5, "UNDER-USED", 2.0),
    (_arms(0, 0.5, 0.2, sep=(0, 1, 0)), 0.5, "UNDER-USED", 2.0),                          # D == T counts (>= T)
    (_arms(0, 0.4999, 0.2, sep=(0, 1, 0)), 0.5, "INCONCLUSIVE", None),                     # just below T
    (_arms(0, 1.0, 3.0, sep=(0, 1, 1)), 0.5, "UNDER-USED", 4.0),                           # best of the qualifying
    (_arms(0, 3.0, 1.0, sep=(0, 0, 1)), 0.5, "UNDER-USED", 4.0),                           # an unseparated big D does not qualify
    (_arms(0, 3.0, 0.2, sep=(0, 0, 0)), 0.5, "INCONCLUSIVE", None),                        # not separated
    (_arms(-2, -1, -3, neg=(1, 1, 1)), 0.5, "AT-OPTIMUM", None),
    (_arms(-0.5, 0, 0, neg=(1, 0, 0)), 0.5, "AT-OPTIMUM", None),                           # D_0.5 == -T counts (<= -T)
    (_arms(-0.4999, 0, 0, neg=(1, 0, 0)), 0.5, "INCONCLUSIVE", None),
    (_arms(-2, 0.3, 0.2, neg=(0, 0, 0)), 0.5, "INCONCLUSIVE", None),                       # D_0.5 <= -T but NOT separated
    (_arms(0.1, 0.2, 0.1), 0.5, "INCONCLUSIVE", None),
])
def test_outcome_rows(arms, T, want, best):
    r = GR.outcome(arms, T)
    assert r["outcome"] == want and r["best_k"] == best


def test_hurts_above_one_is_reported_and_feeds_only_at_optimum_clause_two():
    r = GR.outcome(_arms(-2, -1, -3, neg=(1, 1, 1)), 0.5)
    assert r["outcome"] == "AT-OPTIMUM" and r["hurts_k_gt_1"] == [2.0, 4.0] and r["half_hurts"]
    r = GR.outcome(_arms(0, -1, -3, neg=(0, 1, 1)), 0.5)                                   # k > 1 hurts but 0.5 does not: not AT-OPTIMUM
    assert r["outcome"] == "INCONCLUSIVE" and r["hurts_k_gt_1"] == [2.0, 4.0]


# ---- end to end on synthetic CSVs -------------------------------------------------------------------------------------------------------
def test_under_used_end_to_end(tmpm):
    w = _w(tmpm, "under")
    rc, r = run(w, {"0p5": -1.0, "2": 2.0, "4": 1.0}, "v")
    assert rc == 0 and r["status"] == "OK" and r["outcome"] == "UNDER-USED" and r["best_k"] == 2.0
    assert r["controls_all_pass"] and abs(r["per_k"]["k=2.0"]["D_x100"] - 2.0) < 1e-3, "D_k must be k MINUS 1 (positive when k scores higher)"
    assert abs(r["F"] - 0.2) < 1e-3 and abs(r["T"] - 0.5) < 1e-3
    assert r["per_k"]["k=2.0"]["separated_above_0_both_seeds"] and r["per_k"]["k=0.5"]["separated_below_0_both_seeds"]
    for tag in ("0p5", "2", "4"):
        assert r["controls"][f"G1_record_k{tag}"]["pass"] and r["controls"][f"G1-MUT_k{tag}"]["pass"]
    assert set(r["per_k"]["k=2.0"]["sub_scores_x100_beside"]) == {"NC", "DAC", "TTC", "EP", "C"}
    assert r["tier"].startswith("T1-family") and r["prereg"].endswith(GR.PREREG_SHA)


def test_at_optimum_end_to_end(tmpm):
    r = run(_w(tmpm, "atopt"), {"0p5": -2.0, "2": -1.0, "4": -3.0}, "v")[1]
    assert r["outcome"] == "AT-OPTIMUM" and r["hurts_k_gt_1"] == [2.0, 4.0]


def test_inconclusive_end_to_end(tmpm):
    r = run(_w(tmpm, "inc"), {"0p5": 0.05, "2": 0.05, "4": 0.05}, "v")[1]
    assert r["status"] == "OK" and r["outcome"] == "INCONCLUSIVE" and r["best_k"] is None


def test_large_but_unseparated_d_is_not_under_used(tmpm):
    """D_2 = +2.0 (>= T) but the gain is carried by opposite per-log offsets: the paired interval straddles 0."""
    w = _w(tmpm, "unsep")
    off = {"2": [(-1) ** i * 0.06 for i in range(N_LOG)], "4": [(-1) ** i * 0.06 for i in range(N_LOG)]}
    r = run(w, {"0p5": 0.0, "2": 2.0, "4": 2.0}, "v", off=off, noise=0.02)[1]
    assert r["per_k"]["k=2.0"]["D_ge_T"] and not r["per_k"]["k=2.0"]["separated_above_0_both_seeds"]
    assert r["outcome"] == "INCONCLUSIVE"


# ---- controls: each deliberate regression must STOP the read -----------------------------------------------------------------------
def _stopped(r, key):
    assert r["status"] == "STOPPED_CONTROL_FAILED" and "outcome" not in r and key in r["failed_controls"], r.get("failed_controls")


def test_g1_wrong_after_value_stops(tmpm):
    w = _w(tmpm, "g1a")
    bad = _record(2.0)
    first = next(iter(bad["gates_after"]))
    bad["gates_after"][first][0] += 1e-6
    bad["gates_at_end"] = copy.deepcopy(bad["gates_after"])
    rc, r = run(w, {"0p5": 0.0, "2": 2.0, "4": 1.0}, "v", recs={"2": bad})
    assert rc == 3
    _stopped(r, "G1_record_k2")


def test_g1_record_defects_stop(tmpm):
    w = _w(tmpm, "g1b")
    for key, rec, label in (("G1_record_k4", dict(_record(4.0), rc=1), "G1_record_k4"),
                            ("G1_record_k2", _record(2.0, md5="e3190a46b908fcbbf296f1918240f5d6"), "G1_record_k2"),   # the RAW ckpt md5
                            ("G1_record_k0p5", dict(_record(0.5), all_loads_identical=False), "G1_record_k0p5")):
        tag = label.split("_k")[-1]
        _stopped(run(w, {"0p5": 0.0, "2": 1.0, "4": 1.0}, "v", recs={tag: rec})[1], label)


def test_g1_arms_must_share_gates_before(tmpm):
    w = _w(tmpm, "g1c")
    other = _record(4.0)
    other["gates_before"]["core.decoder.layers.0.bev_wp.gate"] = [0.5]
    other["gates_after"] = GS.expected_after(other["gates_before"], 4.0)
    other["gates_at_end"] = copy.deepcopy(other["gates_after"])
    r = run(w, {"0p5": 0.0, "2": 1.0, "4": 1.0}, "v", recs={"4": other})[1]
    _stopped(r, "G1_same_checkpoint_gates_before")


def test_g1_mut_arm_goes_red_with_a_blind_checker(tmpm):
    """Deliberate regression of G1-MUT itself: a verify_record that accepts everything makes the 3-of-4 mutant pass G1 -> the control must FAIL."""
    w = _w(tmpm, "g1mut")
    blind = os.path.join(w.tmp, "gate_scale_blind.py")
    src = open(os.path.join(CODE, "gate_scale.py"), encoding="utf-8").read()
    assert src.count("def verify_record(") == 1
    open(blind, "w", encoding="utf-8").write(src.replace("def verify_record(", "def _real_verify_record(") + "\n\ndef verify_record(rec, k, *, expect_layers=4):\n    return []\n")
    rc, r = run(w, {"0p5": 0.0, "2": 1.0, "4": 1.0}, "v", extra=["--gate-scale-py", blind])
    assert rc == 3 and "G1-MUT_k2" in r["failed_controls"] and "outcome" not in r


def test_g2_identity_failure_stops(tmpm):
    w = _w(tmpm, "g2")
    w.id_ok = w._id("id_bad.json", False, 0.01, False)
    _stopped(run(w, {"0p5": 0.0, "2": 1.0, "4": 1.0}, "v")[1], "G2_identity_k1_vs_plain_smoke20")
    w.id_ok = w._id("id_ok2.json", True, 0.0, False)
    w.id_mut = w._id("idm_green.json", True, 0.0, True)               # a mutate arm that reads PASS = a blind identity check
    _stopped(run(w, {"0p5": 0.0, "2": 1.0, "4": 1.0}, "v")[1], "G2_identity_k1_vs_plain_smoke20")
    w.id_mut = w._id("idm_ok.json", False, 0.05, True)
    w.id_vis = w._id("idv_blind.json", True, 0.0, False)              # the k = 2 smoke equal to the plain roll: the knob is not visible
    _stopped(run(w, {"0p5": 0.0, "2": 1.0, "4": 1.0}, "v")[1], "G2b_k2_smoke_differs_from_plain")


def test_g3_missing_token_and_failed_counts_stop(tmpm):
    w = _w(tmpm, "g3")
    args = w.args({"0p5": 0.0, "2": 1.0, "4": 1.0}, os.path.join(w.tmp, "v.json"))
    p = args[args.index("--k2-s0") + 1]
    df = pd.read_csv(p)
    df[df["token"] != "t03_04"].to_csv(p, index=False)                # one token dropped
    assert GR.main(args) == 3
    r = json.load(open(os.path.join(w.tmp, "v.json")))
    _stopped(r, "G3_count_guards")
    assert "token set differs" in r["controls"]["G3_count_guards"]["refusal"]
    w2 = _w(tmpm, "g3b")
    args = w2.args({"0p5": 0.0, "2": 1.0, "4": 1.0}, os.path.join(w2.tmp, "v.json"))
    q = args[args.index("--k4-s1") + 1]
    json.dump({"status": "FAIL", "log_failed": 0}, open(q[:-4] + ".counts.json", "w"))
    assert GR.main(args) == 3
    _stopped(json.load(open(os.path.join(w2.tmp, "v.json"))), "G3_count_guards")
    w3 = _w(tmpm, "g3c")                                              # no counts.json at all: refused (never read on a CSV alone)
    args = w3.args({"0p5": 0.0, "2": 1.0, "4": 1.0}, os.path.join(w3.tmp, "v.json"))
    os.remove(args[args.index("--k1-s0") + 1][:-4] + ".counts.json")
    assert GR.main(args) == 3
    _stopped(json.load(open(os.path.join(w3.tmp, "v.json"))), "G3_count_guards")


def test_g4_self_pair_mutation_stops(tmpm):
    """A mutated estimator (the pair difference shifted by 0.001) makes the self-pair non-zero -> G4 must STOP the read."""
    w = _w(tmpm, "g4")
    src = open(BARS8, encoding="utf-8").read()
    marker = "    dd = a - b\n"
    assert src.count(marker) == 1
    mut = os.path.join(w.tmp, "navsim_bars8_mut.py")
    open(mut, "w", encoding="utf-8").write(src.replace(marker, "    dd = a - b + 0.001\n"))
    args = w.args({"0p5": 0.0, "2": 1.0, "4": 1.0}, os.path.join(w.tmp, "v.json"))
    args[args.index("--bars8-path") + 1] = mut
    assert GR.main(args) == 3
    r = json.load(open(os.path.join(w.tmp, "v.json")))
    assert r["status"] == "STOPPED_CONTROL_FAILED" and any(k.startswith("G4_self_pair") for k in r["failed_controls"])


def test_no_outcome_key_unless_all_controls_pass(tmpm):
    w = _w(tmpm, "nokey")
    r = run(w, {"0p5": -2.0, "2": 3.0, "4": 3.0}, "ok")[1]
    assert r["status"] == "OK" and "outcome" in r
    w.id_ok = w._id("bad.json", False, 1.0, False)
    r = run(w, {"0p5": -2.0, "2": 3.0, "4": 3.0}, "bad")[1]
    assert "outcome" not in r and "per_k" not in r
