"""The gate and the reader of HAct 2: what they refuse, and what their numbers mean. The checks on real data carry their own planted faults (``hact2_gate.py``)."""
import dataclasses
import json
import os
import subprocess
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
import hact2_gate as G  # noqa: E402
import hact2_read as RD  # noqa: E402
import hact2_train as TR  # noqa: E402


def argv(name="h2-Wa0", tap="14", **change):
    e = {**{p: "x" for p in TR.PATHS}, **G.PROFILES[name]["expect"], "tap": tap, **change}
    return [q for k, v in e.items() if v is not None for q in ("--" + k, v)]


def test_every_lever_has_a_literal_and_every_other_value_is_refused():
    for n, p in G.PROFILES.items():
        assert G.argv_refusals(p, argv(n), "14") == []
    assert set(G.RECIPE) | {"future", "say", "seed", "passes", "tap", "device"} == {f.name.replace("_", "-") for f in dataclasses.fields(TR.FitConfig)} | {"device"}
    p = G.PROFILES["h2-Wa0"]
    for f in dataclasses.fields(TR.FitConfig):
        k = f.name.replace("_", "-")
        assert any(k in w for w in G.argv_refusals(p, argv(**{k: "7"}), "14")), k
        assert any(k in w for w in G.argv_refusals(p, argv(**{k: None}), "14")), k
    assert G.argv_refusals(p, argv() + ["--probe-steps", "5"], "14") and G.argv_refusals(p, argv(), "end") and G.argv_refusals(p, argv() + ["--lr", "0.0003"], "14")


def test_a_lever_built_otherwise_or_not_measured_is_named():
    c = TR.fit_config(TR.parser().parse_args(argv()))
    got = {**dataclasses.asdict(c), "_model": dict(G.MODEL), "_steps": [4, 6, 4]}
    assert G.compare(c, got) == []
    for f in dataclasses.fields(TR.FitConfig):
        for bad in ("other", None):
            assert [w.split(":")[0] for w in G.compare(c, {**got, f.name: bad})] == [f.name]
        assert G.compare(c, {k: v for k, v in got.items() if k != f.name})
    assert G.compare(c, {**got, "w_sig": 1.2e-4}) and G.compare(c, {**got, "ema": 0.998}) and G.compare(c, {**got, "_model": {**G.MODEL, "dp": 128}}) and G.compare(c, {**got, "_steps": [4, 6, 3]})


def test_the_pair_without_free_correction_differs_only_there():
    for sz in "af":
        for s in "01":
            w, c, p, q = (G.PROFILES[f"h2-{n}{sz}{s}"]["expect"] for n in "WCPQ")
            assert p == {**w, "say": "factors", "p-hum": "0.0"} and q == {**c, "say": "factors", "p-hum": "0.0"} and w["say"] == c["say"] == "free" and q == {**p, "future": "copy"}
            m, n = (G.PROFILES[f"h2-{n}{sz}{s}"]["expect"] for n in "MN")
            assert m == {**p, "w-sel": "0.0"} and n == {**q, "w-sel": "0.0"} and p["w-sel"] == "1.0"


def test_the_arms_with_room_differ_only_there():
    for sz in "af":
        for s in "01":
            m, n, g, h = (G.PROFILES[f"h2-{n}{sz}{s}"]["expect"] for n in "MNGH")
            assert g == {**m, "ahead": "corners", "w-gap": "0.2"} and h == {**g, "future": "copy"} and m["ahead"] == n["ahead"] == "middle" and m["w-gap"] == n["w-gap"] == "0.0"
    c = lambda n: TR.fit_config(TR.parser().parse_args(argv(n)))
    assert "gap" in G.terms_of(c("h2-Ga0")) and "gap" in G.terms_of(c("h2-Hf1")) and "gap" not in G.terms_of(c("h2-Ma0")) and G.terms_of(c("h2-Ma0")) + ("gap",) == G.terms_of(c("h2-Ga0"))


def test_the_arms_on_the_real_drive_differ_only_there():
    for sz in "af":
        for s in "01":
            m, n, g, d, k, e = (G.PROFILES[f"h2-{n}{sz}{s}"]["expect"] for n in "MNGDKE")
            assert d == {**m, "path": "driven"} and k == {**n, "path": "driven"} == {**d, "future": "copy"} and e == {**g, "path": "driven"}
            assert all(G.PROFILES[f"h2-{q}{sz}{s}"]["expect"]["path"] == "drawn" for q in "WCPQMNGH")


def test_the_arms_against_learning_by_heart_differ_only_there():
    lay, out = {"mirror": "0.5", "turn": "10.0", "shift": "2.0"}, {"drop": "0.1"}
    for sz in "af":
        for s in "01":
            m, r, u, a, v = (G.PROFILES[f"h2-{n}{sz}{s}"]["expect"] for n in "MRUSV")
            assert r == {**m, **lay, **out} and a == {**m, **lay} and (sz == "f" or v == {**m, **out} and u == {**r, "future": "copy"})      # the full sizes of V and U are the arms Vf0 and Uf0 now
            assert all(float(G.PROFILES[f"h2-{q}{sz}{s}"]["expect"][k]) == 0 for q in "WCPQMNGHDKE" for k in (*lay, *out))


def test_the_arm_with_older_pictures_differs_only_there_and_its_clock_is_checked():
    for sz in "af":
        for s in "01":
            m, a, y = (G.PROFILES[f"h2-{n}{sz}{s}"]["expect"] for n in "MLY")
            assert a == {**m, "older": "2"} and y == {**a, "future": "copy"}
    assert all(G.PROFILES[f"h2-{q}a0"]["expect"]["older"] == "0" for q in "WCPQMNGHDKERUSV")
    n = 60
    v = np.linspace(4, 12, n).astype(np.float32)
    keys = [("L", i) for i in range(n + 3)]
    P = dict(token=np.array([f"t{i}" for i in range(n)]), older=np.stack([np.arange(n) + 1, np.arange(n)], -1), v0=v, a0=np.zeros(n, np.float32), yr=np.zeros(n, np.float32), older_pose=np.stack([np.stack([-v * t, 0 * v, 0 * v], -1) for t in (1.0, 1.5)], 1))
    ix = {f"t{i}": {"log": "L", "pos": i + 3} for i in range(n)}
    assert G.check_older(P, keys, ix) == [] and G.check_older({k: w for k, w in P.items() if k != "older"}, keys, ix) == []
    assert G.check_older({**P, "older": P["older"][:, ::-1]}, keys, ix) and G.check_older({**P, "older_pose": P["older_pose"][:, ::-1]}, keys, ix) and G.check_older({**P, "older": np.where(np.arange(n)[:, None] < 45, -1, P["older"])}, keys, ix)


def test_how_a_scene_was_laid_out_is_read_off_the_places():
    import torch
    from tanitad.models import hact2 as M
    g = torch.Generator().manual_seed(0)
    x = torch.rand(8, 6, 1, generator=g) * 10 * torch.arange(1, 13) * 0.5
    q = {"cand": torch.stack([x, (torch.rand(8, 6, 1, generator=g) - 0.4) * 0.02 * x ** 2], -1), "ego": torch.ones(8, 3)}
    f = torch.tensor([1.5, -0.5, np.radians(7.0)]).float().expand(8, 3)
    same, moved = G.laid_out(q, q["cand"], "drawn"), G.laid_out(q, M.placed(f, q["cand"] * torch.tensor([1.0, -1.0])), "drawn")
    assert len(same) >= 6 and all(not a and t < 1e-3 and d < 1e-3 for a, t, d in same) and all(a and abs(t - 7) < 1e-2 and abs(d - 1.5) < 1e-2 for a, t, d in moved) and len(moved) == len(same)


def test_a_configuration_takes_nothing_undeclared():
    assert G.check_hyg()["status"] == "PASS" and G.check_hyg(G.G.LaxFit)["status"] == "FAIL"


def test_a_collision_needs_a_road_user_at_the_car():
    t = np.array([0.5, 1, 1.5, 2, 3, 4, 5, 6])
    fan = np.stack([10 * t, 0 * t], -1)[None, None].repeat(3, 0)              # 10 m/s straight on
    box = np.zeros((3, 2, 11, 5))
    box[:, 0, :, 0], box[:, 0, :, 3:] = 22, (4, 2)                          # stands 22 m ahead: reached after about 2 s
    box[:, 1, :, 0], box[:, 1, :, 3:] = -30, (4, 2)
    P = dict(token=np.arange(3), fan=fan, box=box, box_ok=np.ones((3, 2, 11), bool), t_fail=np.full((3, 1, 4), 20))
    assert G.contact(P) == {"n": 3, "share": 1.0} and G.contact({**P, "box": box + [40, 0, 0, 0, 0]})["share"] == 0 and G.contact({**P, "t_fail": np.full((3, 1, 4), 5)})["share"] == 0
    assert G.contact({**P, "t_fail": np.full((3, 1, 4), 255)}) == {"n": 0, "share": 0.0}


def test_no_run_without_a_pass_file(tmp_path, capsys, monkeypatch):
    monkeypatch.delenv("HACT_GATE_TOKEN", raising=False)
    assert TR.main(argv()) == 5 and "ZZREFUSE_no_gate_pass" in capsys.readouterr().out
    f = tmp_path / "PASS_x.json"
    f.write_text(json.dumps({"runner": "hact_gate", "kind": "launch-gate-token", "verdict": "PASS", "binding": {}}))
    why = " ".join(G.token_refusals(str(f), argv()))
    assert "not a pass file of this gate" in why and "signature" in why and "argv" in why and "tree" in why


# ---- reader
@pytest.fixture()
def pack(tmp_path):
    n, rg = 40, np.random.default_rng(0)
    t = np.ones((n, 149, 5))
    t[:, 1, 1] = 0                                                         # plan 1 leaves the road
    t[:, 2, 4] = 0.4                                                       # plan 2 is slow
    key = np.tile(-np.arange(149.0), (n, 1))
    key[:, 140:] = -np.inf
    P = dict(token=np.array([f"t{i}" for i in range(n)]), log=np.array([f"l{i // 4}" for i in range(n)]), key=key, terms=t, ddc=np.ones((n, 149)), off_cmd=np.zeros((n, 149), int), cmd=np.array([0, 1] * (n // 2)),
             fan=np.zeros((n, 149, 8, 2)), log_xy=np.zeros((n, 16, 2)), log_ok=np.ones((n, 16), bool), city=np.array(["a", "b"] * (n // 2)))
    P["off_cmd"][:, 3], P["ddc"][:, 3], P["fan"][:, 3, 5, 1] = 1, 0, 2.0
    np.savez(tmp_path / "p.npz", **P)

    def arm(name, plan):
        r = np.zeros((n, 149, 3))
        r[:, plan, 0] = 100
        np.savez(tmp_path / name, token=P["token"], res=r)
        return str(tmp_path / name)
    return P, str(tmp_path / "p.npz"), arm


def test_table_says_what_each_pick_costs(pack, tmp_path):
    P, f, arm = pack
    o = RD.table(P, {"road": [arm("a.npz", 1)], "slow": [arm("b.npz", 2), arm("c.npz", 0)], "rules": [arm("d.npz", 3)]}, ["planner", "slow"])
    assert o["level"]["planner"]["PDMS"] == [100] and o["level"]["road"]["PDMS"] == [0] and o["level"]["road"]["zero"] == [100] and o["level"]["slow"]["PDMS"] == [75, 100] and o["level"]["best plan"]["PDMS"] == [100]
    assert o["difference"]["slow - planner"]["PDMS"][0] == -12.5 and o["difference"]["road - planner"]["DAC"][0] == -100 and o["difference"]["rules - planner"]["PDMS"] == [0, 0, 0]
    assert o["level"]["rules"]["command"] == [0] and o["level"]["rules"]["direction"] == [0] and o["level"]["rules"]["human_m"] == [2] and o["level"]["planner"]["command"] == [100]
    assert RD.main(["table", "--pack", f, "--arms", "slow=" + "+".join(str(tmp_path / x) for x in ("b.npz", "c.npz")), "--by-city", "--out", str(tmp_path / "o.json")]) == 0
    c = json.load(open(tmp_path / "o.json", encoding="utf-8"))["city"]
    assert c["a"]["scenes"] == 20 and c["a"]["slow"][0] == -12.5


def test_the_interval_draws_logs_not_scenes():
    log = np.repeat(["a", "b"], 50)
    d = np.where(log == "a", 1.0, -1.0)
    assert RD.boot(d, log) == [0.0, -1.0, 1.0]                              # two logs that disagree say nothing, however many scenes they hold
    m, lo, hi = RD.boot(np.r_[np.ones(50), np.full(50, np.nan)], log)
    assert m == 1.0 and hi == 1.0


def test_picks_of_other_scenes_are_refused(pack):
    P, f, arm = pack
    q = arm("a.npz", 1)
    with pytest.raises(SystemExit):
        RD.picks({**P, "token": P["token"][::-1]}, q)


def test_runner_and_gate_name_the_same_options(tmp_path):
    """The launch script's own literals against the gate's."""
    here = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    p = os.path.join(here, "TanitAD Research Lab/Architecture & Inference/Research/2026-12-24-hact/thor/run_h2.sh")
    if not os.path.exists(p):
        pytest.skip("run script not in this tree")
    s = open(p, encoding="utf-8").read()
    code = s.split("<<PY\n", 1)[1].split("\nPY\n", 1)[0].replace("$G/", str(tmp_path).replace("\\", "/") + "/").replace("$TAP", "14").replace("$S/", os.path.join(here, "stack", "scripts").replace("\\", "/") + "/")
    for n, prof in G.PROFILES.items():                                      # the script's own code writes the options of every arm the gate knows, but for the arms whose chain takes the argv of an earlier run as it ran
        if n.startswith(("h2-Np", "h2-Nu", "h2-Ug")):
            continue
        subprocess.run([sys.executable, "-c", code, n[3:]], check=True, timeout=60)
        v = json.load(open(tmp_path / f"argv_{n}.json", encoding="utf-8"))
        assert G.argv_refusals(prof, v, "14") == [], n


def test_the_arm_whose_encoder_learns_and_its_twin_differ_only_there():
    for s in "01":
        m, t, b = (G.PROFILES[f"h2-{n}f{s}"]["expect"] for n in "MTB")
        assert b == {**m, "passes": "2", "lr": "0.0002", "start": G.START} and t == {**b, "eye-rank": "32", "eye-blocks": "8", "eye-lr": "0.0001"}
    assert all(p["expect"]["eye-rank"] == "0" and p["expect"]["start"] == "none" for n, p in G.PROFILES.items() if n[3] not in "TBZAXOIJF" and not n.startswith(("h2-Vf", "h2-Uf", "h2-Np", "h2-Nu", "h2-Ug"))) and len(G.START) == len(G.START_UG) == 16


def test_the_arms_with_simulated_scenes_differ_only_in_their_scenes():
    for s in "01":
        for n, of in ("ZT", "AB"):
            a, b = G.PROFILES[f"h2-{n}f{s}"], G.PROFILES[f"h2-{of}f{s}"]
            assert a["expect"] == b["expect"] and a["scenes"][0] > b["scenes"][1] and a["scenes"][0] <= 82977 + 56907 <= a["scenes"][1]
        a, b, z = (G.PROFILES[f"h2-{n}f{s}"] for n in "XBA")
        assert a["expect"] == b["expect"] and b["scenes"][1] < a["scenes"][0] <= 82977 + 17818 <= a["scenes"][1] < z["scenes"][0]


def test_the_teacher_and_the_one_that_learns_from_it_differ_from_their_twin_only_there():
    for s in "01":
        b, o, i = (G.PROFILES[f"h2-{n}f{s}"] for n in "BOI")
        assert o["expect"] == {**b["expect"], "truth": "1"} and i["expect"] == {**b["expect"], "soft": "0.8"} and i["scenes"] == b["scenes"] and o["scenes"][1] < b["scenes"][0]
    assert all((p["expect"]["truth"], p["expect"]["soft"]) == ("0", "0.0") for n, p in G.PROFILES.items() if n[3] not in "OI")


@pytest.mark.parametrize("name", ["h2-Of0", "h2-If0", "h2-Bf0"])
def test_faults_a_teacher_rules_out_must_be_refused_by_the_model(tmp_path, monkeypatch, name):
    """The planted faults of the two arms on made-up measurements: the model's own refusal is seen, a fault that gets built or another error is not taken for one."""
    np.savez(tmp_path / "p.npz", older=np.zeros(1))
    c = TR.fit_config(TR.parser().parse_args(argv(name)))
    said = []

    def built(q, *r, **k):
        try:
            TR.model_config(q)
        except ValueError as e:
            said.append(str(e))
            raise
        return {**dataclasses.asdict(q), "_model": dict(G.MODEL), "_steps": list(G.CLOCKS["ROLL"])}
    monkeypatch.setattr(G, "measure", built)
    ev, bad = G.check_dvb(c, str(tmp_path / "p.npz"), "none", "cpu")
    assert ev["status"] == "PASS" and bad["caught"], (ev, bad)
    assert len(said) == {"h2-Of0": 4, "h2-If0": 3, "h2-Bf0": 0}[name] and all("teacher" in s for s in said)
    if name != "h2-Bf0":
        monkeypatch.setattr(G, "measure", lambda q, *r, **k: {**dataclasses.asdict(q), "_model": dict(G.MODEL), "_steps": list(G.CLOCKS["ROLL"])})
        assert any("mirror" in m and "not refused" in m for m in G.check_dvb(c, str(tmp_path / "p.npz"), "none", "cpu")[1]["missed"])

        def broken(q):
            raise ValueError("the file is not there")
        monkeypatch.setattr(G, "measure", lambda q, *r, **k: broken(q) if q.mirror else built(q))
        with pytest.raises(ValueError, match="not there"):
            G.check_dvb(c, str(tmp_path / "p.npz"), "none", "cpu")


def test_beliefs_from_a_teacher_that_knew_the_drive_or_about_another_scene_are_named(tmp_path):
    rg, n = np.random.default_rng(0), 6000
    tf = np.where(rg.random((n, 6, 4)) < 0.4, 22, 255).astype(np.uint8)
    haz = np.full((n, 6, 8, 4), -6.0, np.float16)
    haz[:, :, 4] = np.where(tf == 22, 3.0, -6.0)                             # 2.2 s: the fifth half second
    log, by = np.array([f"d{i % 10}" for i in range(n)]), np.arange(n) % 2
    np.savez(tmp_path / "p.npz", log=log, t_fail=tf, key=np.zeros((n, 6)))
    np.savez(tmp_path / "s.npz", haz=haz, by=by, drives0=np.array(["d1", "d3", "d5", "d7", "d9"]), drives1=np.array(["d0", "d2", "d4", "d6", "d8"]))
    a = type("A", (), dict(packs=str(tmp_path / "p.npz"), soft_file=str(tmp_path / "s.npz")))
    assert G.check_soft(a) == [] and "trained on" in G.check_soft(a, swap=True)[0] and "no better" in G.check_soft(a, slip=1000)[0]


@pytest.mark.parametrize("stored", (False, True))
def test_simulated_scenes_are_known_by_their_pictures_in_either_form(tmp_path, stored):
    """The arm that reads stored numbers of simulated scenes was refused on 2026-12-27: the check knew them only as plain pictures."""
    for d, toks, key in (("real", ["a", "b"], "log_1"), ("sim", ["s-1", "s-2"], None)):
        os.makedirs(tmp_path / d)
        np.savez(tmp_path / f"{d}.npz", token=np.array(toks + (["stray"] if d == "sim" else [])))
        json.dump({"items": [[[key or f"sim:{t}", j], ["x", "y", 0]] for t in toks for j in (-1, 0)]}, open(tmp_path / d / "frames.json", "w", encoding="utf-8"))
        json.dump({} if stored or d == "real" else {"only_pictures": True}, open(tmp_path / d / "state.json", "w", encoding="utf-8"))
    was = {"a": {"log": "log_1", "pos": 3}, "b": {"log": "log_1", "pos": 9}}
    idx = G.with_simulated(was, f"{tmp_path / 'real.npz'},{tmp_path / 'sim.npz'}", f"{tmp_path / 'real' / 'cells.npy'},{tmp_path / 'sim' / 'cells.npy'}")
    assert idx["a"] == was["a"] and idx["s-1"] == {"log": "sim:s-1", "pos": 0} and idx["s-2"]["pos"] == 0 and "stray" not in idx and set(was) == {"a", "b"}


def test_the_pass_file_binds_the_pictures_where_no_numbers_are_stored(tmp_path):
    """The rehearsal of 2026-12-27 ended here: a set of simulated pictures has no cells.npy."""
    for d in ("real", "sim"):
        os.makedirs(tmp_path / d)
        for f in ("rig.npy", "basis.npz"):
            (tmp_path / d / f).write_bytes(f.encode())
        np.savez(tmp_path / f"{d}.npz", token=np.array([d]))
        json.dump({"n": 2, "done": 2, "tap": "14", "patch_grid": "26x64", "sha": "x", **({"only_pictures": True} if d == "sim" else {})}, open(tmp_path / d / "state.json", "w", encoding="utf-8"))
        np.savez(tmp_path / d / "basis.npz", mu=np.zeros(2), v=np.zeros(2), sd=np.ones(2))
    np.save(tmp_path / "real" / "cells.npy", np.zeros((2, 3)))
    for e in (".bin", ".npz"):
        (tmp_path / f"a.pics{e}").write_bytes(b"one" + e.encode())
    json.dump({"items": [[["sim:sim", j], ["file", str(tmp_path / "a.pics"), j + 1]] for j in (-1, 0)]}, open(tmp_path / "sim" / "frames.json", "w", encoding="utf-8"))
    a = type("A", (), dict(packs=f"{tmp_path / 'real.npz'},{tmp_path / 'sim.npz'}", cells=f"{tmp_path / 'real' / 'cells.npy'},{tmp_path / 'sim' / 'cells.npy'}", start_file="none", weights="none", soft_file="none", levels="none", own_pack="none", around_files="none", free_plans="none"))
    x = G.data_print(a)
    assert {"pack0", "pack1", "cells0", "rig0", "state0", "basis0", "rig1", "state1", "basis1", "frames1", "pictures1.0.bin", "pictures1.0.npz"} == set(x)
    (tmp_path / "a.pics.bin").write_bytes(b"two.bin")                        # one changed picture file, the same size: another data set
    y = G.data_print(a)
    assert [k for k in x if x[k] != y[k]] == ["pictures1.0.bin"]


def test_the_joint_arm_is_the_adopted_recipe_and_the_new_parts():
    for s in "01":
        t, j = (G.PROFILES[f"h2-{n}f{s}"]["expect"] for n in "TJ")
        assert j == {**t, "cams": "0.5", "w-far": "0.05", "w-man": "0.05", "own": "16"} and t["cams"] == t["w-far"] == t["w-man"] == t["p-goal"] == "0.0" and t["own"] == "0"
    a, b = (G.terms_of(TR.fit_config(TR.parser().parse_args(argv(n)))) for n in ("h2-Tf0", "h2-Jf0"))
    assert set(a) < set(b) and {"far", "next", "light", "lat", "lon", "six", "own_far", "own_occ_T", "own_see_S"} <= set(b) and not {"own_haz", "own_prog", "own_ref", "own_com"} & set(b)


def test_the_arms_whose_levels_have_spaces_of_their_own_differ_from_their_twins_only_there():
    for s in "01":
        for n, of in (("Fj", "Jf"), ("Ft", "Tf")):
            a, b = G.PROFILES[f"h2-{n}{s}"], G.PROFILES[f"h2-{of}{s}"]
            assert a["expect"] == {**b["expect"], "w-spread": G.SPREAD} and b["expect"]["w-spread"] == "0.0" and float(G.SPREAD) > 0 and a["scenes"] == b["scenes"]
            t, u = (set(G.terms_of(TR.fit_config(TR.parser().parse_args(argv(q))))) for q in (f"h2-{n}{s}", f"h2-{of}{s}"))
            new = {f"{k}_{q}" for k in ("spread", "keep") for q in "OTS"}
            assert t - u == new | ({"own_" + q for q in new} if n == "Fj" else set()) and u < t


def test_the_arms_with_the_further_moments_are_their_twins_with_more_scenes():
    for s in "01":
        for n, of in (("Np", "Tp"), ("Nu", "Uf")):
            a, b = G.PROFILES[f"h2-{n}{s}"], G.PROFILES[f"h2-{of}{s}"]
            assert a["expect"] == b["expect"] and a["scenes"][0] > b["scenes"][1] and a["scenes"][0] <= 82977 + 63135 <= a["scenes"][1]


def test_the_pictures_encoded_again_are_those_with_stored_numbers_where_there_are_any():
    """Red with: a fixed place in the batch, which in a run over several packs compares fewer than four pictures when only one pack keeps its numbers."""
    fr = [1] * 5 + [0] * 2 + [3, 4, 5]
    assert G.to_compare(fr, [True] * 10) == [0, 1, 9, 8] and G.to_compare(fr, [False] * 10) == [0, 1, 9, 8]
    assert G.to_compare(fr, [j in (3, 5) for j in range(10)]) == [3, 0, 5, 9]


def test_the_pass_file_binds_the_files_of_official_scenes_whose_numbers_are_not_kept(tmp_path, monkeypatch):
    """Red with: only stored pictures of the form ("file", ...) bound, or a refusal of the others."""
    import hact_data as D
    monkeypatch.setattr(D, "v2ep", lambda t: str(tmp_path / f"{t}.pt"))
    for t in ("a", "b"):
        (tmp_path / f"{t}.pt").write_bytes(t.encode() * 5)
    os.makedirs(tmp_path / "x")
    np.savez(tmp_path / "x.npz", token=np.array(["a"]))
    (tmp_path / "x" / "rig.npy").write_bytes(b"r")
    np.savez(tmp_path / "x" / "basis.npz", mu=np.zeros(2), v=np.zeros(2), sd=np.ones(2))
    json.dump({"n": 3, "done": 3, "tap": "14", "patch_grid": "26x64", "sha": "x", "only_pictures": True}, open(tmp_path / "x" / "state.json", "w", encoding="utf-8"))
    json.dump({"items": [[["g", 0], ["v2ep", "a", 0]], [["g", 1], ["v2ep", "a", 1]], [["g", 2], ["v2ep", "b", 0]]]}, open(tmp_path / "x" / "frames.json", "w", encoding="utf-8"))
    a = type("A", (), dict(packs=str(tmp_path / "x.npz"), cells=str(tmp_path / "x" / "cells.npy"), start_file="none", weights="none", soft_file="none", levels="none", own_pack="none", around_files="none", free_plans="none"))
    x = G.data_print(a)
    assert set(x) == {"pack0", "rig0", "state0", "basis0", "frames0", "scene_files0"} and x["scene_files0"]["bytes"] == 10
    (tmp_path / "b.pt").write_bytes(b"another")
    assert G.data_print(a)["scene_files0"]["sha256"] != x["scene_files0"]["sha256"]


def test_the_test_record_covers_every_test_file_of_this_model():
    """Red with: a new test file that nobody adds to the list. Until 2026-12-30 the files of the own plans, of the joined arm and of the vehicle model were run by hand only."""
    here = os.path.dirname(os.path.abspath(__file__))
    src = open(os.path.join(os.path.dirname(here), "scripts", "hact2_gate.py"), encoding="utf-8").read()
    own = src[src.index("G.OWN = ("):].split(")")[0]
    files = {f[:-3] for f in os.listdir(here) if f.startswith(("test_hact2", "test_vehicle")) and f.endswith(".py")}
    assert files and all(f'"{f}"' in own for f in files), sorted(f for f in files if f'"{f}"' not in own)
