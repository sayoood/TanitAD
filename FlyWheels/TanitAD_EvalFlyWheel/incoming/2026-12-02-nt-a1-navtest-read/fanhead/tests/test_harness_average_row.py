"""MM 2026-12-03: NAVSIM appends an ``average`` aggregate row to every score CSV.  The harness reader must drop it (as
navsim_bars8.read_scores_csv does) and must still count a REAL extra token, so K5 keeps its teeth."""
import fan_headroom as FH


def _csv(path, toks, extra_rows=()):
    lines = ["idx,token,valid,no_at_fault_collisions,drivable_area_compliance,ego_progress,time_to_collision_within_bound,comfort,driving_direction_compliance,score"]
    for i, t in enumerate(list(toks) + list(extra_rows)):
        lines.append(f"{i},{t},True,1.0,1.0,1.0,1.0,1.0,1.0,0.9")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return str(path)


def test_average_row_is_dropped(tmp_path):
    toks = [f"tok{i:04d}" for i in range(5)]
    h = FH.load_harness_csv(_csv(tmp_path / "h.csv", toks, extra_rows=("average",)))
    assert set(h) == set(toks)


def test_k5_still_fails_on_a_real_extra_token(tmp_path):
    toks = [f"tok{i:04d}" for i in range(5)]
    h = FH.load_harness_csv(_csv(tmp_path / "h.csv", toks, extra_rows=("average", "stray_token")))
    assert set(h) == set(toks) | {"stray_token"}
    cov = {s: {"fan": set(toks), "seam": set(toks), "scores": set(toks), "harness": set(h)} for s in ("s0", "s1")}
    assert not FH.k5_coverage(toks, cov, len(toks))["pass"]
    cov = {s: {"fan": set(toks), "seam": set(toks), "scores": set(toks), "harness": set(toks)} for s in ("s0", "s1")}
    assert FH.k5_coverage(toks, cov, len(toks))["pass"]


def test_pod_scripts_have_no_crlf():
    import glob
    import os
    here = os.path.dirname(os.path.abspath(__file__))
    for p in glob.glob(os.path.join(os.path.dirname(here), "pod", "*.sh")):
        assert b"\r\n" not in open(p, "rb").read(), f"{p} has CRLF line endings (the pod's bash refuses them)"
