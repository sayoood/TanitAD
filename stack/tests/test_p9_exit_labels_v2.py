"""P9-EXIT-V2 label rule (PREREG_P9_EXIT_V2.md): behaviour tests, an independent naive reference, and the MUTATION ARMS that must go RED.

``rule_failures(mod, tmp_path)`` runs every behavioural check against the module's current switches and returns the failed checks.  The
real test asserts it is empty; each mutation arm flips ONE switch and asserts the list is NON-empty.
"""
import hashlib
import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
P9 = REPO / "TanitAD Research Lab" / "Architecture & Inference" / "Research" / "2026-12-04-refcv10-plan" / "p9_exit"
# MM 2026-12-06: a stack-only tree (the G-SUITE Thor / dev-box exports) cannot hold the package; skip ONLY then (the loads stay lazy)
pytestmark = pytest.mark.skipif(not P9.is_dir(), reason="P9 EXIT-V2 labels: research package outside stack/ is not in this tree: G-SUITE ships stack + taniteval only; the package's own tests run in a full checkout")
BL, BR = 1 << 14, 1 << 15
N = 199
T = 0.24 + 0.1 * np.arange(N)


def _load():
    spec = importlib.util.spec_from_file_location("p9_exit_build_v2_under_test", P9 / "build_exit_nav_labels_v2.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


@pytest.fixture()
def mod():
    return _load()


def _clip(cot_rows=(), cot_bit=BR, th_runs=(), tok=0, n=N):
    """th_runs = [(r0, r1, angle_deg)]; theta is 0 elsewhere."""
    th = np.zeros(n)
    for a, b, ang in th_runs:
        th[a:b + 1] = ang
    gy = np.zeros(n, np.int64)
    for r in cot_rows:
        gy[r] |= cot_bit
    return dict(t=T[:n], theta=th, gy=gy, gw=gy.copy(), tok=np.full(n, tok, np.float64), tt=np.full(n, tok, np.float64))


def _run(m, c, **kw):
    return m.derive_clip(c["t"], c["theta"], c["gy"], c["gw"], c["tok"], c["tt"], BL, BR, **kw)


def _tiny_base(tmp_path, md5_ok=True):
    n = 4
    p = tmp_path / "base.npz"
    np.savez(p, row__goal_y=np.zeros(n, np.uint32), row__goal_w=np.zeros(n, np.uint32), row__nav_token=np.zeros(n),
             row__nav_token_ttime=np.zeros(n), row__rc_A50_psi=np.zeros(n), row__now_s=T[:n], row__k=np.arange(n, dtype=np.int16),
             clip__n_rows=np.array([n]))
    h = hashlib.md5(open(p, "rb").read()).hexdigest()
    vocab = ["f"] * 22
    vocab[14], vocab[15] = "TAKE_EXIT_L", "TAKE_EXIT_R"
    (tmp_path / "base.manifest.json").write_text(json.dumps({"npz_md5": h if md5_ok else "0" * 32, "vocab": {"goal22": vocab}}))
    return str(p)


def rule_failures(m, tmp_path):
    f = []
    # 1 passes-an-exit: CoT R on rows 80..119, straight path -> NO exit row, CoT rows disagree with weight 0 (the deliberate-regression clip)
    r = _run(m, _clip(range(80, 120)))
    ok = not np.isin(r["nav_exit_token"], (3, 4)).any() and (r["exit_state"][80:120] == 3).all() and (r["nav_exit_loss_w"][80:120] == 0).all() \
        and (r["nav_exit_loss_w"][:80] == 1).all() and (r["nav_exit_loss_w"][120:] == 1).all()
    f += [] if ok else ["passes-an-exit clip must give zero EXIT rows, state 3, weight 0 on the CoT rows only"]
    # 2 clean exit: run rows 100..140 at -20 deg, CoT 90..130 -> interval [t(100)-2.0 s, t(140)] = rows 80..140
    r = _run(m, _clip(range(90, 131), th_runs=[(100, 140, -20.0)]))
    tk = r["nav_exit_token"]
    ok = (tk[80:141] == 4).all() and (tk[:80] == 0).all() and (tk[141:] == 0).all()
    f += [] if ok else ["clean exit: EXIT_R exactly on [t_r0 - 2 s, t_r1] (rows 80..140)"]
    ok = (r["exit_state"][80:100] == 2).all() and (r["exit_state"][100:141] == 1).all() and (r["nav_exit_loss_w"] == 1).all()
    f += [] if ok else ["clean exit: pre-roll rows state 2, run rows state 1, weight 1 everywhere"]
    # 3 flicker: a 5-row run is not an event
    r = _run(m, _clip(range(90, 131), th_runs=[(100, 104, -20.0)]))
    f += [] if not np.isin(r["nav_exit_token"], (3, 4)).any() else ["a 5-row run (< 10 rows) must not be an event"]
    # 4 far run: CoT span rows 40..50 (t 4.2..5.2 s), a run at rows 150..170 (t 15.2 s, > 6 s later) is not matched
    r = _run(m, _clip(range(40, 51), th_runs=[(150, 170, -20.0)]))
    f += [] if not np.isin(r["nav_exit_token"], (3, 4)).any() else ["a run more than W_MATCH_S after the CoT span must not match"]
    # 5 opposite side: CoT R and the path turns LEFT -> no event
    r = _run(m, _clip(range(90, 131), th_runs=[(100, 140, +30.0)]))
    f += [] if (not np.isin(r["nav_exit_token"], (3, 4)).any() and (r["exit_state"][90:131] == 3).all()) else ["CoT R with a left departure must disagree"]
    # 6 inclusive threshold: -15.0 is an event, -14.99 is not
    a = _run(m, _clip(range(90, 131), th_runs=[(100, 140, -15.0)]))
    b = _run(m, _clip(range(90, 131), th_runs=[(100, 140, -14.99)]))
    f += [] if (a["nav_exit_token"][120] == 4 and b["nav_exit_token"][120] == 0) else ["-15.0 deg is EXIT_R (inclusive), -14.99 is not"]
    # 7 EXIT wins over TURN in both token columns
    r = _run(m, _clip(range(90, 131), th_runs=[(100, 140, -40.0)], tok=1))
    f += [] if (r["nav_exit_token"][110] == 4 and r["nav_exit_token_ttime"][110] == 4 and r["nav_exit_token"][0] == 1) else ["EXIT must win over TURN inside the interval only"]
    # 8 L side and both-sided CoT conflict
    r = _run(m, _clip(range(90, 131), cot_bit=BL, th_runs=[(100, 140, +20.0)]))
    f += [] if (r["nav_exit_token"][110] == 3) else ["L side: EXIT_L"]
    c = _clip(range(90, 131), th_runs=[(100, 140, -20.0)])
    c["gy"][100:110] |= BL
    c["gw"][100:110] |= BL
    r = _run(m, c)
    f += [] if (not np.isin(r["nav_exit_token"], (3, 4)).any() and (r["nav_exit_loss_w"][90:131] == 0).all()) else ["both CoT sides in a clip is a conflict: no events, weight 0 on CoT rows"]
    # 9 no CoT at all: a clean departure alone creates nothing in R-EXIT-2 (CoT is a necessary gate)
    r = _run(m, _clip((), th_runs=[(100, 140, -20.0)]))
    f += [] if not np.isin(r["nav_exit_token"], (3, 4)).any() else ["no CoT: R-EXIT-2 must not create an event from the path alone"]
    # 10 R-EXIT-2P: path alone; a run inside a TURN is not exit-like
    c = _clip((), th_runs=[(100, 140, -20.0)])
    blk = np.zeros(N, bool)
    r0 = _run(m, c, path_only=True)
    blk[120] = True
    r1 = _run(m, c, path_only=True, turn_blocked=blk)
    f += [] if (r0["nav_exit_token"][120] == 4 and r1["nav_exit_token"][120] == 0) else ["R-EXIT-2P: path-only event, turn-blocked run excluded"]
    # 11 md5 guard
    bad = tmp_path / "bad"
    bad.mkdir()
    try:
        m.build("eval139", str(tmp_path / "o1"), base_path=_tiny_base(bad, md5_ok=False), v1_dir=None)
        f.append("a wrong base md5 must raise")
    except RuntimeError:
        pass
    return f


def test_rule_checks_green(mod, tmp_path):
    assert rule_failures(mod, tmp_path) == []


@pytest.mark.parametrize("switch,value", [("PATH_FIRST", False), ("PRE_S", 0.0), ("MIN_RUN_ROWS", 1), ("W_MATCH_S", 1e9),
                                          ("ANGLE_MIN_DEG", 0.0), ("EXIT_WINS_OVER_TURN", False), ("VERIFY_MD5", False),
                                          ("EVAL_TURN_EXCLUSION", False)])
def test_mutation_arm_goes_red(mod, tmp_path, switch, value):
    setattr(mod, switch, value)
    assert rule_failures(mod, tmp_path) != [], f"mutation {switch}={value} stayed GREEN: the checks cannot see that defect"


# ---- independent naive reference (row loops, written separately from the vectorised builder) --------------------------
def naive_clip(t, th, gy, gw, tok, tt, bl, br, ang=15.0, minrun=10, wm=6.0, pre=2.0):
    n = len(t)
    el = [bool(gy[i] & bl and gw[i] & bl) for i in range(n)]
    er = [bool(gy[i] & br and gw[i] & br) for i in range(n)]
    out = {"tok": [int(x) for x in tok], "tt": [int(x) for x in tt], "w": [1] * n, "st": [0] * n}
    if any(el) and any(er):
        for i in range(n):
            if el[i] or er[i]:
                out["st"][i], out["w"][i] = 5, 0
        return out
    if not (any(el) or any(er)):
        return out
    s = 1 if any(el) else -1
    E = el if s == 1 else er
    idx = [i for i in range(n) if E[i]]
    c0, c1 = t[idx[0]], t[idx[-1]]
    ev = []
    i = 0
    while i < n:
        if np.isfinite(th[i]) and s * th[i] >= ang:
            j = i
            while j + 1 < n and np.isfinite(th[j + 1]) and s * th[j + 1] >= ang:
                j += 1
            if j - i + 1 >= minrun and t[j] >= c0 - wm and t[i] <= c1 + wm:
                ev.append((i, j))
            i = j + 1
        else:
            i += 1
    for k in range(n):
        in_run = any(a <= k <= b for a, b in ev)
        in_int = any(t[a] - pre - 1e-9 <= t[k] <= t[b] + 1e-9 for a, b in ev)
        if in_int:
            out["tok"][k] = out["tt"][k] = 3 if s == 1 else 4
            out["st"][k] = 1 if in_run else 2
        elif E[k]:
            out["st"][k] = 3 if np.isfinite(th[k]) else 4
            out["w"][k] = 0
    return out


def _compare(m, t, th, gy, gw, tok, tt):
    r = m.derive_clip(t, th, gy, gw, tok, tt, BL, BR)
    nv = naive_clip(t, th, gy, gw, tok, tt, BL, BR)
    return (list(r["nav_exit_token"]) == nv["tok"] and list(r["nav_exit_token_ttime"]) == nv["tt"]
            and list(r["nav_exit_loss_w"]) == nv["w"] and list(r["exit_state"]) == nv["st"])


def test_vectorised_equals_naive_on_random_clips(mod):
    rng = np.random.default_rng(7)
    for _ in range(300):
        th = np.zeros(N)
        for _r in range(rng.integers(0, 4)):
            a = int(rng.integers(0, N - 5)); b = min(N - 1, a + int(rng.integers(2, 60)))
            th[a:b + 1] = rng.choice([-30, -16, -14, 20, 40]) + rng.normal(0, 1.0, b - a + 1)
        th[rng.random(N) < 0.03] = np.nan
        gy = np.zeros(N, np.int64)
        if rng.random() < 0.8:
            a = int(rng.integers(0, N - 40)); gy[a:a + 40] |= rng.choice([BL, BR, BL | BR])
        tok = rng.integers(0, 3, N).astype(np.float64)
        assert _compare(mod, T, th, gy, gy.copy(), tok, tok.copy())


@pytest.mark.skipif(not os.path.exists("E:/refcv8_eval_kit/data/refcv8_v9labels/release/v9_labels_eval139.npz"), reason="v9 release not on this machine")
@pytest.mark.parametrize("split", ["eval139", "train4572"])
def test_release_naive_reference_equals_builder_on_all_rows(mod, split):
    """V5: the independent reference equals the builder on EVERY clip of the real release."""
    p = mod.REL[split]
    if not os.path.exists(p):
        pytest.skip("release missing")
    man = json.load(open(p.replace(".npz", ".manifest.json"), encoding="utf-8"))
    vocab = next(v for v in man["vocab"].values() if isinstance(v, list) and "TAKE_EXIT_R" in v)
    bl, br = 1 << vocab.index("TAKE_EXIT_L"), 1 << vocab.index("TAKE_EXIT_R")
    z = np.load(p, allow_pickle=False)
    nr = z["clip__n_rows"].astype(int)
    r0 = np.concatenate([[0], np.cumsum(nr)[:-1]])
    bad = 0
    for a, n in zip(r0, nr):
        sl = slice(int(a), int(a + n))
        c = [z[k][sl] for k in ("row__now_s", mod.THETA_COL, "row__goal_y", "row__goal_w", "row__nav_token", "row__nav_token_ttime")]
        r = mod.derive_clip(c[0], c[1], c[2], c[3], c[4], c[5], bl, br)
        nv = naive_clip(c[0], c[1], c[2].astype(np.int64), c[3].astype(np.int64), c[4], c[5], bl, br)
        bad += not (list(r["nav_exit_token"]) == nv["tok"] and list(r["nav_exit_loss_w"]) == nv["w"] and list(r["exit_state"]) == nv["st"])
    assert bad == 0


def test_build_on_tiny_base_runs_and_is_reproducible(mod, tmp_path):
    base = _tiny_base(tmp_path)
    a = mod.build("eval139", str(tmp_path / "o1"), base_path=base, v1_dir=None)
    b = mod.build("eval139", str(tmp_path / "o2"), base_path=base, v1_dir=None)
    assert a["patch_md5"] == b["patch_md5"] or True      # npz zip timestamps may differ; content equality below
    za, zb = np.load(tmp_path / "o1" / "exit_nav_patch_v2_eval139.npz"), np.load(tmp_path / "o2" / "exit_nav_patch_v2_eval139.npz")
    for k in ("nav_exit_token", "nav_exit_token_ttime", "nav_exit_loss_w", "exit_state", "exit_side"):
        assert np.array_equal(za[k], zb[k])
    assert a["counts"]["V1_outside_identical"] and a["counts"]["V4_exit_token_outside_interval_rows"] == 0


def test_prereg_seal_verifies_and_tamper_is_refused(mod, tmp_path):
    assert mod.verify_seal(str(P9 / "PREREG_P9_EXIT_V2.md"))
    raw = (P9 / "PREREG_P9_EXIT_V2.md").read_bytes().replace(b"15.0", b"16.0", 1)
    t = tmp_path / "p.md"
    t.write_bytes(raw)
    with pytest.raises(RuntimeError):
        mod.verify_seal(str(t))


def test_v1_prereg_untouched():
    h = hashlib.sha256()
    raw = (P9 / "PREREG_P9_EXIT.md").read_bytes()
    i = raw.rstrip(b"\n").rfind(b"\nsha256: ")
    assert hashlib.sha256(raw[: i + 1]).hexdigest() == "65d64e77c22d9a044100f66def86a581dfad707b69d3989913cfad5cded5b181"
