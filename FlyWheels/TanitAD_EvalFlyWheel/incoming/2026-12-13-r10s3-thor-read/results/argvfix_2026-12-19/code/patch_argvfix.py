"""MM 4a3d05 2026-12-19: D-S3-ARGVFIX-1. s3_argv_val counted each flag over the WHOLE config.json; the trainer's config carries
`argv` AND `argv_effective`, so every flag read twice and a finished S3 run was refused (ZZREFUSE_run_no_stop_step / _run_no_steps).
Usage: python patch_argvfix.py <kit dir> [--lib-only | --test-only]. Exact-count edits; aborts on any mismatch. Writes LF bytes."""
import sys, pathlib

kit = pathlib.Path(sys.argv[1])
mode = sys.argv[2] if len(sys.argv) > 2 else "all"

LIB_OLD = """  local flat v
  flat=$(tr -d ' \\n\\r\\t' < "$THOR_RUN/config.json" 2>/dev/null)
"""
LIB_NEW = """  # MM 4a3d05 2026-12-19 (D-S3-ARGVFIX-1): counted INSIDE the `"argv":[...]` list, never over the whole file. The trainer's config.json carries the
  # top-level `argv` (refc_v3_train.py:11865) AND `argv_effective` (both 241 tokens on nt-r10s3h-s0, MEASURED) plus a nested EMPTY
  # anchors.artifact_provenance.argv, so the whole-file count read every flag twice and refused the finished run as "zero or several times".
  # `"argv_effective":[` never matches `"argv":[`; a nested empty argv adds nothing; a flag repeated inside argv is still refused.
  # Same fix as stack/ops/r9e2_read/e2read_launch_k2dc02cl.sh item (h), 2026-11-22.
  local flat v
  flat=$(tr -d ' \\n\\r\\t' < "$THOR_RUN/config.json" 2>/dev/null | grep -oE '"argv":\\[[^]]*\\]')
"""

TEST_ANCHOR = """def test_ZZREFUSE_admit_stopped_is_s2_only(fake):
"""
TEST_NEW = """@pytest.mark.parametrize("spec", ARMBOUND, ids=rid)
def test_the_trainers_config_with_argv_effective_reads_each_flag_once(fake, spec):
    # MM 4a3d05 2026-12-19 (D-S3-ARGVFIX-1): the REAL trainer's config.json (nt-r10s3h-s0, MEASURED) carries `argv` AND `argv_effective`
    # (241 tokens each) and a nested EMPTY anchors.artifact_provenance.argv. Counted over the whole file, every flag read twice and the
    # finished run was refused as ZZREFUSE_run_no_stop_step / ZZREFUSE_run_no_steps. This kit's fixtures wrote `argv` alone.
    a = ["--arm", "x", "--steps", "24956", "--snapshot-steps", "15598,18717,21837,24956", "--stop-at-step", "21837", "--seed", "0"]
    cfg = {"arm": "x", "seed": 0, "argv": a, "argv_effective": list(a), "anchors": {"artifact_provenance": {"argv": []}}}
    wr(str(runp(fake, spec) / "config.json"), json.dumps(cfg, indent=2))
    out = refusals(dry(fake, spec).stdout)
    assert not [m for m, _ in RUN_BREAKS if m in out], out
    # a flag repeated INSIDE argv is still refused by name (the guard's meaning is unchanged)
    cfg["argv"] = a + ["--stop-at-step", "21837"]
    wr(str(runp(fake, spec) / "config.json"), json.dumps(cfg, indent=2))
    assert "ZZREFUSE_run_no_stop_step" in refusals(dry(fake, spec).stdout)


"""


def edit(path, old, new, count=1):
    b = path.read_bytes().decode("utf-8")
    assert "\r\n" not in b, f"{path}: CRLF file, refusing"
    n = b.count(old)
    assert n == count, f"{path}: anchor count {n} != {count}"
    path.write_bytes(b.replace(old, new).encode("utf-8"))
    print(f"EDITED {path.name} ({n})")


if mode in ("all", "--lib-only"):
    edit(kit / "thor" / "thor_s3_lib.sh", LIB_OLD, LIB_NEW)
if mode in ("all", "--test-only"):
    edit(kit / "tests" / "test_s3_guards.py", TEST_ANCHOR, TEST_NEW + TEST_ANCHOR)
print("ZZPATCH-OK")
