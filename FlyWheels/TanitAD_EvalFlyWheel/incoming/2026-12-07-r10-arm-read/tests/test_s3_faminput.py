"""r10_s3_faminput: the S3 outcome's family input built from the REAL A1X-C family dumps (A1X-C minus A1 stands in for an H-F pair, both inference seeds, the same dumps standing
in for both training seeds). Validation is the outcome module's own (family_guard / compute_outcome). Value tests read the SOURCE json at the quoted key paths. Run the WHOLE file."""
import copy
import json
import os

import pytest

import r10_s3_faminput as FI
import r10_s3_outcome as O
import test_s3_outcome as TO

KIT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
INC = os.path.abspath(os.path.join(KIT, ".."))
FAMD = os.path.join(INC, "2026-12-06-a1xc-read", "results", "read", "families")
S3D = os.path.join(INC, "2026-12-11-s3fam", "results", "a1xc")
FAM = {"s0": os.path.join(FAMD, "families_A1XC_minus_A1_R8_LEGAL.json"), "s1": os.path.join(FAMD, "families_A1XC_minus_A1_R8_LEGAL_s1.json")}
S3F = {"s0": os.path.join(S3D, "s3fam_a1xc_minus_a1_R8_LEGAL.json"), "s1": os.path.join(S3D, "s3fam_a1xc_minus_a1_R8_LEGAL_s1.json")}
T = ("s0", "s1")


def J(p):
    return json.load(open(p, encoding="utf-8"))


def docs():
    return {i: {"families": J(FAM[i]), "s3fam": J(S3F[i])} for i in T}


def sources(mut=None):
    d = docs()
    if mut:
        mut(d)
    return {t: {i: {"families": copy.deepcopy(d[i]["families"]), "s3fam": copy.deepcopy(d[i]["s3fam"])} for i in T} for t in T}


def at(doc, path):
    for k in path:
        doc = doc[k]
    return doc


# ---------------------------------------------------------------------------------------------------------------------- (1) the real dumps
def test_real_A1XC_dumps_build_and_pass_the_outcomes_own_family_validation():
    fams = FI.build(sources())
    g = FI.validate(fams)                          # r10_s3_outcome.family_guard: refuses an absent / malformed cell
    assert set(fams) == set(T) and all(set(fams[t]) == set(T) for t in T)
    for name, (fam, _) in O.DECIDING.items():
        for t in T:
            for i in T:
                assert name in fams[t][i][fam]
    # tgp_err_m: the real seams carry no TGP field -> UNAVAILABLE with the instrument's reason and n, so the guard is INCOMPLETE, never silently passing
    c = fams["s0"]["s0"]["tactical"]["tgp_err_m"]
    assert c["status"] == "UNAVAILABLE" and c["n"] == 12146 and "TGP" in c["reason"]
    assert g["incomplete"] and {m["cell"] for m in g["missing_cells"]} == {"tgp_err_m"} and len(g["missing_cells"]) == 4
    # the same record goes through compute_outcome end to end: INCOMPLETE_FAMILIES (CLAUDE.md four-family rule 5)
    assert TO.run(families=fams)["outcome"] == "INCOMPLETE_FAMILIES"


def test_mapped_numbers_equal_the_source_values_at_the_quoted_key_paths():
    d = docs()
    fams = FI.build(sources())
    for t in T:
        for i in T:
            for cell, (blk, src, path) in FI.CELL_MAP.items():
                got = fams[t][i][blk][cell]
                if cell == "tgp_err_m":
                    continue
                raw = at(d[i][src], path)
                for k in ("delta", "lo", "hi"):
                    assert got[k] == raw[k], (t, i, cell, k)
                assert got["status"] == "OK" and got["n_windows"] == raw["n_windows"] and got["n_episodes"] == raw["n_episodes"]
    # pinned literals read from the dumps (sign: A1XC - A1)
    assert fams["s0"]["s0"]["tactical"]["TAC_traj_lat_correct"]["delta"] == 0.004
    assert fams["s0"]["s1"]["tactical"]["TAC_traj_lat_correct"]["delta"] == 0.0038
    assert fams["s0"]["s0"]["strategic"]["s_goal_endpoint_error_m"]["delta"] == -0.0501
    assert fams["s1"]["s1"]["strategic"]["s_goal_endpoint_error_m"]["delta"] == -0.0438
    assert fams["s0"]["s0"]["strategic"]["s_dec_adherent"]["delta"] == -0.0076
    # the two inference seeds really differ in the source, so a seed swap cannot hide
    assert J(FAM["s0"])["paired"]["families"]["tactical"]["TAC_traj_lat_correct"]["delta"] != J(FAM["s1"])["paired"]["families"]["tactical"]["TAC_traj_lat_correct"]["delta"]


def test_an_available_tgp_cell_maps_and_the_unavailable_record_is_not_invented():
    def mut(d):
        for i in T:
            s = d[i]["s3fam"]
            s["families"]["tactical_goal_setting"] = {"tgp_err_m": {"status": "OK", "delta": 0.25, "lo": 0.1, "hi": 0.4, "n_windows": 12146, "n_episodes": 136}}
            del s["unavailable"]["tactical_goal_setting"]
    fams = FI.build(sources(mut))
    c = fams["s1"]["s0"]["tactical"]["tgp_err_m"]
    assert (c["status"], c["delta"], c["lo"], c["hi"]) == ("OK", 0.25, 0.1, 0.4)
    g = FI.validate(fams)
    assert not g["incomplete"] and g["tripped_cells"] == ["tgp_err_m"] and TO.run(families=fams)["outcome"] == "NULL (FAMILY-GUARD)"


def test_a_CANNOT_RULE_source_cell_is_passed_through_not_promoted():
    def mut(d):
        r = d["s0"]["families"]["paired"]["families"]["tactical"]["TAC_traj_lon_correct"]
        r.update({"status": "CANNOT-RULE", "reason": "5 logs < 8", "n": 99})
    c = FI.build(sources(mut))["s0"]["s0"]["tactical"]["TAC_traj_lon_correct"]
    assert (c["status"], c["reason"], c["n"]) == ("CANNOT-RULE", "5 logs < 8", 99)


def test_whole_strategic_unavailable_maps_every_strategic_cell_with_reason_and_n():
    def mut(d):
        s = d["s1"]["s3fam"]
        del s["families"]["strategic"]
        s["unavailable"]["strategic"] = {"status": "UNAVAILABLE", "n": 12146, "reason": "no navtest_inputs"}
    fams = FI.build(sources(mut))
    for cell in ("s_dec_adherent", "s_goal_endpoint_error_m", "s_goal_heading_err_rad", "s_goal_lateral_offset_m", "s_goal_route_progress_token_ratio"):
        c = fams["s0"]["s1"]["strategic"][cell]
        assert (c["status"], c["n"], c["reason"]) == ("UNAVAILABLE", 12146, "no navtest_inputs")
    assert fams["s0"]["s0"]["strategic"]["s_dec_adherent"]["status"] == "OK"
    assert FI.validate(fams)["incomplete"]


def test_cli_writes_the_input_and_refuses_with_exit_2(tmp_path):
    spec = tmp_path / "src.json"
    spec.write_text(json.dumps({t: {i: {"families": FAM[i], "s3fam": S3F[i]} for i in T} for t in T}), encoding="utf-8")
    out = tmp_path / "fi.json"
    assert FI.main(["--sources", str(spec), "--out", str(out)]) == 0
    assert J(str(out))["families"]["s0"]["s0"]["tactical"]["TAC_traj_lat_correct"]["delta"] == 0.004
    spec.write_text(json.dumps({"s0": {}}), encoding="utf-8")
    assert FI.main(["--sources", str(spec), "--out", str(out)]) == 2


# ---------------------------------------------------------------------------------------------------------------------- (2) RED arms
def test_RED_a_renamed_source_key_refuses_naming_it():
    def mut(d):
        t = d["s0"]["families"]["paired"]["families"]["tactical"]
        t["TAC_traj_latcorrect"] = t.pop("TAC_traj_lat_correct")
    with pytest.raises(FI.FamInputRefusal, match="TAC_traj_lat_correct"):
        FI.build(sources(mut))

    def mut2(d):
        s = d["s1"]["s3fam"]["families"]["strategic"]
        s["s_goal_endpoint_err_m"] = s.pop("s_goal_endpoint_error_m")
    with pytest.raises(FI.FamInputRefusal, match="s_goal_endpoint_error_m"):
        FI.build(sources(mut2))

    def mut3(d):
        r = d["s0"]["families"]["paired"]["families"]["tactical"]["TAC_traj_lon_correct"]
        r["delta_x"] = r.pop("delta")
    with pytest.raises(FI.FamInputRefusal, match="delta"):
        FI.build(sources(mut3))


def test_RED_a_family_dropped_from_the_source_refuses_and_the_outcome_still_refuses_if_the_builder_is_bypassed():
    def mut(d):
        del d["s0"]["families"]["paired"]["families"]["tactical"]
    with pytest.raises(FI.FamInputRefusal, match="tactical"):
        FI.build(sources(mut))

    def mut2(d):
        del d["s0"]["s3fam"]["families"]["strategic"]          # and no unavailable/strategic record either
    with pytest.raises(FI.FamInputRefusal, match="strategic"):
        FI.build(sources(mut2))
    # a family dropped from the BUILT input is the outcome's own refusal (exactly as the outcome defines)
    fams = FI.build(sources())
    del fams["s1"]["s0"]["strategic"]
    with pytest.raises(O.OutcomeRefusal, match="missing input"):
        FI.validate(fams)
    with pytest.raises(FI.FamInputRefusal, match="s1"):
        FI.build({"s0": sources()["s0"]})


def test_RED_a_sign_or_seed_swap_is_refused_by_the_direction_and_seed_tag_checks():
    # sign swap: a dump read as F - H
    def sign(d):
        d["s0"]["families"]["direction"] = "A1_R8_LEGAL - A1XC_R8_LEGAL"
    with pytest.raises(FI.FamInputRefusal, match="direction"):
        FI.build(sources(sign))
    with pytest.raises(FI.FamInputRefusal, match="direction"):
        FI.build(sources(), h="A1", f="A1XC")
    # seed swap: the s1 dumps mapped to inference seed s0
    s = sources()
    for t in T:
        s[t]["s0"], s[t]["s1"] = s[t]["s1"], s[t]["s0"]
    with pytest.raises(FI.FamInputRefusal, match="seed"):
        FI.build(s)
    # a half swap (families from s1, s3fam from s0) is refused too
    s = sources()
    s["s0"]["s0"]["families"] = s["s0"]["s1"]["families"]
    with pytest.raises(FI.FamInputRefusal, match="seed"):
        FI.build(s)


def test_RED_value_tests_catch_a_mapping_that_swaps_sign_or_seed(monkeypatch):
    """mutate the builder, not the source: a negating / seed-swapping mapping must make the value check fail (the check has teeth)."""
    d = docs()
    real = FI._ok_cell

    def neg(raw, where, src, path):
        c = real(raw, where, src, path)
        c["delta"] = -c["delta"]
        return c
    monkeypatch.setattr(FI, "_ok_cell", neg)
    fams = FI.build(sources())
    assert fams["s0"]["s0"]["tactical"]["TAC_traj_lat_correct"]["delta"] != d["s0"]["families"]["paired"]["families"]["tactical"]["TAC_traj_lat_correct"]["delta"]
    monkeypatch.setattr(FI, "_ok_cell", real)
    monkeypatch.setattr(FI, "check_direction", lambda *a, **k: None)
    s = sources()
    for t in T:
        s[t]["s0"], s[t]["s1"] = s[t]["s1"], s[t]["s0"]
    swapped = FI.build(s)
    assert swapped["s0"]["s0"]["tactical"]["TAC_traj_lat_correct"]["delta"] == d["s1"]["families"]["paired"]["families"]["tactical"]["TAC_traj_lat_correct"]["delta"] != d["s0"]["families"]["paired"]["families"]["tactical"]["TAC_traj_lat_correct"]["delta"]


def test_RED_a_non_finite_or_boolean_number_is_refused():
    def mut(d):
        d["s0"]["families"]["paired"]["families"]["tactical"]["TAC_traj_lat_correct"]["hi"] = float("nan")
    with pytest.raises(FI.FamInputRefusal, match="hi"):
        FI.build(sources(mut))

    def mut2(d):
        d["s0"]["s3fam"]["families"]["strategic"]["s_dec_adherent"]["lo"] = True
    with pytest.raises(FI.FamInputRefusal, match="lo"):
        FI.build(sources(mut2))
