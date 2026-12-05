#!/usr/bin/env python3
"""db_chk.py -- l3_chk.py for the DEEPBANK arms (T6_s0, T6_s1): `prep | mint | run ARM`.
Same COMMIT, records, evidence, file layout and flow as lever 3's l3_chk.py (imported, read-only); three things are swapped in before its main() runs:
  * arms and argv rules   -> db_argv (ARMS = T6_s0, T6_s1; paths() is lever 3's table)
  * the pair              -> pair_of(T6_sK) = D3K_sK (its argv: <root>/runs/D3K_sK/argv.json)
  * the checker           -> kit2/dscale10k_check_db.py (patch_db.py of lever 3's checker): mints/verifies the token into <root>/runs/T6_sK/gate/gate_gatetok.json
`run` REFUSES (rc 2, nothing started) without a token that binds this exact argv, commit, data, tree, trainer, checker, template and pair.
usage: db_chk.py prep ARM | mint ARM | run ARM   [--root C:/Users/Admin/lever3] [--selfcheck PATH] [--dry-gate-dir DIR]"""
import os
import sys

sys.dont_write_bytecode = True
KIT2 = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
sys.path.insert(0, KIT2)
import db_argv as DBA  # noqa: E402  (also puts lever 3's kit on sys.path)
import l3_chk as L  # noqa: E402

CHECKER = KIT2 + "/dscale10k_check_db.py"


def pair_of(arm):
    kind, seed = arm.split("_s")
    assert kind == "T6", arm
    return f"D3K_s{seed}"


L.A = DBA
L.pair_of = pair_of
L.CHECKER = CHECKER
os.environ.setdefault("DS10K_TMP", KIT2 + "/tmp_cmerge")

if __name__ == "__main__":
    sys.exit(L.main())
