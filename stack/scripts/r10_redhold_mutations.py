#!/usr/bin/env python3
"""r10_redhold_mutations -- the DELIBERATE-REGRESSION arms of tests/test_r10_redhold.py (refcv10 P7(b)+(c)): each mutation edits ONE line of an exported tree, the test file
is run, and the run MUST go RED on the named tests; the tree is restored byte for byte afterwards (also on error). A mutation that leaves the file GREEN is a defect in
the TESTS (the check does not see the line it claims to guard) and this script exits non-zero.

    python scripts/r10_redhold_mutations.py --tree <dir with stack/> --log-dir <dir> [--only NAME]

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
MOD = "stack/tanitad/refs/refcv10_redhold.py"
BUILD = "stack/scripts/build_r10_redhold_labels.py"
GATE = "stack/scripts/launch_gate.py"
#: name -> (file, exact old text (LF), new text, the tests that MUST fail)
MUTATIONS = {
    "delete_patch_line": (
        TRAIN,
        "                    item[\"lon_allowed_v7\"] = _r10rh.override_lon(self._r10_redhold, int(ep.episode_id), int(t) + int(w) - 1 + self._raw_offset(ep), item[\"lon_v7\"], item[\"lon_allowed_v7\"], _x8)\n",
        "                    pass  # MUTATION: the override line deleted\n",
        ("test_attach_dataset_and_the_item_carries_exactly_HOLD_on_the_listed_window_only",
         "test_GREEN_a_patched_row_has_a_nonzero_gradient_on_the_HOLD_logit_and_an_unpatched_control_is_EXACTLY_zero", "test_the_trainer_carries_every_hop_in_order")),
    "md5_check_off": (
        MOD,
        "        if self.md5 != str(expect_md5).strip().lower():\n",
        "        if False:  # MUTATION: the md5 check flipped off\n",
        ("test_store_refuses_a_wrong_md5_a_missing_md5_and_an_empty_set", "test_RED_attach_refuses_a_wrong_release_a_wrong_md5_and_a_store_that_hits_no_window")),
    "count_check_off": (
        BUILD,
        "    if expect_red is not None and cnt[\"ruleC_candidates_with_red_propagated\"] != expect_red:\n",
        "    if False:  # MUTATION: the 3,437 count check flipped off\n",
        ("test_RED_builder_count_check_refuses_a_different_count_and_builds_nothing",)),
    "gate_entry_unwired": (
        GATE,
        "    reasons += rhr\n",
        "    pass  # MUTATION: the R10-REDHOLD G-LIVE reasons dropped\n",
        ("test_the_gate_wires_the_live_check_into_its_reasons",)),
    "dvb_registration_unwired": (
        TRAIN,
        "_r10rh.register_dvb_levers(_dvb.register)\n",
        "pass  # MUTATION: the G-DVB registration dropped\n",
        ("test_GDVB_entries_the_gates_own_coverage_accepts_them_and_the_mismatch_arms", "test_the_trainer_carries_every_hop_in_order")),
    "attach_dataset_deleted": (
        TRAIN,
        "            _r10rh_stats = _r10rh.attach_dataset(ds, args, _j8.manifest[\"md5\"])",
        "            _r10rh_stats = {}; (lambda *a, **k: {})(ds, args, _j8.manifest[\"md5\"])",
        ("test_the_trainer_carries_every_hop_in_order",)),
    "override_ignores_existing_label": (
        MOD,
        "    if excluded or int(lon) >= 0 or bool(allowed.any()) or not src.store.has(sid, k):\n",
        "    if excluded or not src.store.has(sid, k):\n",
        ("test_the_release_labels_are_never_overwritten_and_a_g3_clip_is_masked",)),
    "hold_id_wrong": (
        MOD,
        "HOLD_V7 = 5\n",
        "HOLD_V7 = 4\n",
        ("test_hold_id_is_pinned_to_the_vocabulary", "test_attach_dataset_and_the_item_carries_exactly_HOLD_on_the_listed_window_only")),
}


def _read(p: Path) -> bytes:
    return p.read_bytes()


def run_one(name: str, tree: Path, log_dir: Path) -> bool:
    rel, old, new, must = MUTATIONS[name]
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
        _stk = str((tree / "stack").resolve()).replace("\\", "/")
        _code = ("import sys,os; sys.path.insert(0,%r); import tanitad; assert tanitad.__file__.replace(chr(92),'/').startswith(%r), tanitad.__file__; "
                 "import pytest; raise SystemExit(pytest.main(['-q','-rf','-p','no:cacheprovider','tests/test_r10_redhold.py']))" % (_stk, _stk))
        r = subprocess.run([sys.executable, "-c", _code], cwd=str(tree / "stack"), env=env,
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
