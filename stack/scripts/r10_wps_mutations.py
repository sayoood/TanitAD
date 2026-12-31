#!/usr/bin/env python3
"""r10_wps_mutations -- the DELIBERATE-REGRESSION arms of tests/test_r10_wps.py (refcv10 P1 R10-WPS): each mutation edits ONE line of an exported tree, the test file
is run, and the run MUST go RED on the named tests; the tree is restored byte for byte afterwards (also on error). A mutation that leaves the file GREEN is a defect in
the TESTS (the check does not see the line it claims to guard) and this script exits non-zero.

    python scripts/r10_wps_mutations.py --tree <dir with stack/> --log-dir <dir> [--only NAME]

It mutates the tree it is given -- NEVER run it on a checkout you care about; run it on an exported copy (`git archive <tip> stack taniteval | tar -x`). Commit headroom on the
dev box: one pytest process at a time, only when (CommitLimit - CommittedBytes) >= 6 GB (the caller's job; this script runs them sequentially).
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

TRAIN = "stack/scripts/refc_v3_train.py"
WPS = "stack/tanitad/refs/refcv10_wps.py"
LAB = "stack/tanitad/refs/refcv10_wps_labels.py"
SAMPLER = "stack/tanitad/models/refc_bev_coupling.py"
T = "test_"
BLD = "stack/scripts/build_r10_wps_labels.py"
DRVT = "tests/test_r10_wps_drv.py"
#: name -> (file, exact old text (LF), new text, the tests that MUST fail)
MUTATIONS = {
    "delete_loss_call": (
        TRAIN,
        "    _r10w_term = _r10w.loss_term(model, out, batch, device, extra)\n",
        "    _r10w_term = None  # MUTATION: the loss call deleted\n",
        ("test_GREEN_the_term_is_live_and_its_gradient_reaches_the_heads_the_value_proj_the_bev_branch_the_encoder_and_the_trunk", "test_RED_a_deleted_source_call_goes_RED_by_needle",
         "test_a_sampler_that_never_taps_refuses")),
    "delete_sampler_tap": (
        SAMPLER,
        "            self._wps_tap.add(self._wps_layer, sampled, pos)\n",
        "            pass  # MUTATION: the sampler no longer hands its feature to the tap\n",
        ("test_GREEN_the_term_is_live_and_its_gradient_reaches_the_heads_the_value_proj_the_bev_branch_the_encoder_and_the_trunk", "test_RED_a_deleted_source_call_goes_RED_by_needle")),
    "detach_sampled": (
        WPS,
        "        logits = heads[li](sampled.permute(0, 2, 3, 1).float())",
        "        logits = heads[li](sampled.detach().permute(0, 2, 3, 1).float())  # MUTATION: the head reads a detached copy",
        ("test_GREEN_the_term_is_live_and_its_gradient_reaches_the_heads_the_value_proj_the_bev_branch_the_encoder_and_the_trunk",)),
    "time_alignment_frame1": (
        WPS,
        "        b = torch.from_numpy(src.store.boxes(cid, k))\n",
        "        b = torch.from_numpy(src.store.boxes(cid, 1))  # MUTATION: every slot reads the 0.5 s frame\n",
        ("test_time_alignment_each_slot_reads_its_OWN_frame",)),
    "inside_mask_off": (
        WPS,
        "        valid = lb[\"inside\"] & lab.to(torch.bool).view(-1, 1, 1)\n",
        "        valid = lab.to(torch.bool).view(-1, 1, 1).expand_as(lb[\"inside\"])  # MUTATION: waypoints outside the BEV grid are supervised\n",
        ("test_the_valid_waypoint_count_equals_the_oracle_count",)),
    "distance_clip_off": (
        WPS,
        "        dist = d.min(dim=-1).values.clamp(max=float(d_clip))\n",
        "        dist = d.min(dim=-1).values  # MUTATION: no clip\n",
        ("test_a_point_inside_a_box_is_distance_zero_and_occupied_and_a_far_one_is_clipped",)),
    "md5_check_off": (
        LAB,
        "        if self.md5 != str(expect_md5).strip().lower():\n",
        "        if False:  # MUTATION: the md5 check flipped off\n",
        ("test_store_roundtrip_md5_is_reproducible_and_every_refusal", "test_RED_attach_dataset_refuses_a_gap_a_wrong_instant_and_a_wrong_md5")),
    "begin_deleted": (
        TRAIN,
        "    _r10w.begin(model)       # refcv10 P1 R10-WPS: clear the sampler tap before the training forward (OFF: nothing)\n",
        "    pass  # MUTATION: the tap is not cleared before the forward\n",
        ("test_RED_a_deleted_source_call_goes_RED_by_needle",)),
    "attach_deleted": (
        TRAIN,
        "        _r10w.attach(model, args)  ",
        "        pass  # MUTATION: attach deleted\n        # ",
        ("test_the_trainer_and_the_loader_carry_every_hop",)),
    "gate_live_check_unwired": (
        "stack/scripts/launch_gate.py",
        "    reasons += wlr\n",
        "    pass  # MUTATION: the R10-WPS G-LIVE reasons dropped\n",
        ("test_the_gate_wires_the_live_check_into_its_reasons",)),
    "gate_constant_drivable_unchecked": (
        "stack/scripts/launch_gate.py",
        "    if n_wp > 0 and not n_dp < n_wp:\n",
        "    if False:  # MUTATION\n",
        ("test_the_live_gate_reads_the_smoke_and_every_defect_fails_it",)),
    # ---- 2026-12-06: the `drv` = PDM-DAC-at-cell-centres definition (tests/test_r10_wps_drv.py, numpy only) ----
    "drv_layers_add_connector": (
        LAB,
        'DRIVABLE_LAYERS = ("ROADBLOCK", "INTERSECTION", "CARPARK_AREA")\n',
        'DRIVABLE_LAYERS = ("ROADBLOCK", "ROADBLOCK_CONNECTOR", "INTERSECTION", "CARPARK_AREA")  # MUTATION: the connector polygon is drivable again\n',
        ("test_layer_set_is_pdms_and_excludes_the_connector_polygon", "test_a_roadblock_connector_polygon_extending_beyond_its_lane_connectors_is_not_drivable"), DRVT),
    "drv_builder_reads_every_layer": (
        BLD,
        "    for layer in layers:\n        for mo in objs[layer]:\n            for ext, hl in L.rings_of(mo.polygon):\n",
        "    for layer in objs:  # MUTATION: every fetched layer (incl. ROADBLOCK_CONNECTOR) is unioned\n        for mo in objs[layer]:\n            for ext, hl in L.rings_of(mo.polygon):\n",
        ("test_a_roadblock_connector_polygon_extending_beyond_its_lane_connectors_is_not_drivable",), DRVT),
    "drv_predicate_overlap_not_centre": (
        LAB,
        "        m = points_in_polygon(cx, cy, loc[0], loc[1:])\n",
        "        m = np.zeros(cx.size, bool)  # MUTATION: a cell is drivable if the polygon touches its square (the fillPoly edge fattening), not its centre\n"
        "        for ox, oy in ((0.0, 0.0), (-.125, -.125), (.125, -.125), (-.125, .125), (.125, .125)):\n"
        "            m |= points_in_polygon(cx + ox, cy + oy, loc[0], loc[1:])\n",
        ("test_known_value_a_cell_aligned_rectangle_is_exact_no_edge_fattening", "test_a_cell_whose_centre_is_outside_but_whose_square_overlaps_is_not_drivable"), DRVT),
    "drv_holes_ignored": (
        LAB,
        "        m = points_in_polygon(cx, cy, loc[0], loc[1:])\n",
        "        m = points_in_polygon(cx, cy, loc[0], [])  # MUTATION: holes ignored (exteriors only, as the /1 build)\n",
        ("test_intersection_and_carpark_are_drivable_and_a_hole_is_not",), DRVT),
    "drv_reader_check_off": (
        LAB,
        '        if self.meta.get("drv_def") != DRV_DEF:\n',
        "        if False:  # MUTATION: the reader no longer requires the drivable definition\n",
        ("test_store_carries_drv_def_and_the_reader_refuses_a_store_without_it_even_with_the_right_md5",), DRVT),
}


def _read(p: Path) -> bytes:
    return p.read_bytes()


def run_one(name: str, tree: Path, log_dir: Path) -> bool:
    rel, old, new, must = MUTATIONS[name][:4]
    test_file = MUTATIONS[name][4] if len(MUTATIONS[name]) > 4 else "tests/test_r10_wps.py"
    path = tree / rel
    raw = _read(path)
    crlf = b"\r\n" in raw
    txt = raw.decode("utf-8").replace("\r\n", "\n")
    if txt.count(old) != 1:
        print(f"[mut] {name}: anchor count {txt.count(old)} != 1 in {rel}: the mutation does not apply", flush=True)
        return False
    mut = txt.replace(old, new)
    path.write_bytes((mut.replace("\n", "\r\n") if crlf else mut).encode("utf-8"))
    log = log_dir / f"mutation_{name}.log"
    try:
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1")
        r = subprocess.run([sys.executable, "-I", "-m", "pytest", "-q", "-p", "no:cacheprovider", test_file], cwd=str(tree / "stack"), env=env,
                           capture_output=True, text=True, encoding="utf-8", errors="replace")
        out = r.stdout + r.stderr
    finally:
        path.write_bytes(raw)                                                           # restored byte for byte
    failed = [ln.split("::")[1].split(" ")[0] for ln in out.splitlines() if ln.startswith("FAILED ")]
    missing = [t for t in must if t not in failed]
    ok = r.returncode != 0 and not missing
    log.write_text(f"mutation {name}: {rel}\nOLD: {old.strip()}\nNEW: {new.strip()}\nrc={r.returncode} (RED expected)\nfailed tests: {failed}\n"
                   f"expected-to-fail but did not: {missing}\nVERDICT: {'RED as required' if ok else 'NOT RED -- the tests do not see this line'}\n\n" + out, encoding="utf-8")
    print(f"[mut] {name}: {'RED as required' if ok else 'NOT RED'} ({len(failed)} failed; missing {missing})", flush=True)
    return ok


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree", required=True)
    ap.add_argument("--log-dir", required=True)
    ap.add_argument("--only", default=None)
    a = ap.parse_args(argv)
    tree, logd = Path(a.tree), Path(a.log_dir)
    logd.mkdir(parents=True, exist_ok=True)
    names = [a.only] if a.only else list(MUTATIONS)
    res = {n: run_one(n, tree, logd) for n in names}
    return 0 if all(res.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
