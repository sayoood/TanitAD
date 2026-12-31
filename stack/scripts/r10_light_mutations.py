#!/usr/bin/env python3
"""r10_light_mutations -- the DELIBERATE-REGRESSION arms of tests/test_r10_light_labels.py (refcv10 P7(d)): each mutation edits ONE line of an exported tree, the test file
is run, and the run MUST go RED on the named tests; the tree is restored byte for byte afterwards (also on error). A mutation that leaves the file GREEN is a defect in
the TESTS (the check does not see the line it claims to guard) and this script exits non-zero.

    python scripts/r10_light_mutations.py --tree <dir with stack/> --log-dir <dir> [--only NAME]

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
LIGHT = "stack/tanitad/refs/refcv10_light.py"
#: name -> (file, exact old text (LF), new text, the tests that MUST fail)
MUTATIONS = {
    "delete_override_line": (
        TRAIN,
        "                        item[\"tac_goal_y\"], item[\"tac_goal_w\"] = _r10l.override_goal(self._r10_light, int(ep.episode_id), item[\"tac_goal_y\"], item[\"tac_goal_w\"], _x8)\n",
        "                        pass  # MUTATION: the override line deleted\n",
        ("test_attach_dataset_joins_every_window_and_item_carries_the_override", "test_the_override_touches_ONLY_cell_17_and_off_is_bit_identical",
         "test_GREEN_a_positive_batch_has_a_nonzero_gradient_on_the_TL_RED_query_and_a_w0_control_is_EXACTLY_zero", "test_the_trainer_derives_the_mask_AFTER_the_patch_and_carries_every_hop")),
    "md5_check_off": (
        LIGHT,
        "        if self.md5 != str(expect_md5).strip().lower():\n",
        "        if False:  # MUTATION: the md5 check flipped off\n",
        ("test_store_refuses_a_wrong_md5_a_missing_md5_and_n_pos_zero", "test_RED_attach_dataset_refuses_a_gap_a_wrong_instant_and_a_wrong_md5")),
    "n_pos_check_off": (
        LIGHT,
        "        if self.n_pos == 0:\n",
        "        if False:  # MUTATION: the n_pos == 0 refusal flipped off\n",
        ("test_store_refuses_a_wrong_md5_a_missing_md5_and_n_pos_zero",)),
    "census_patch_deleted": (
        TRAIN,
        "            _cen8 = _r10l.patch_census(_cen8, _r10l_stats)\n",
        "            pass  # MUTATION: the census patch deleted (TL_RED stays masked off)\n",
        ("test_the_trainer_derives_the_mask_AFTER_the_patch_and_carries_every_hop",)),
    "gate_live_check_unwired": (
        "stack/scripts/launch_gate.py",
        "    reasons += llr\n",
        "    pass  # MUTATION: the R10-LIGHT G-LIVE reasons dropped\n",
        ("test_the_gate_wires_the_live_check_into_its_reasons",)),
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
        r = subprocess.run([sys.executable, "-I", "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests/test_r10_light_labels.py"], cwd=str(tree / "stack"), env=env,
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
