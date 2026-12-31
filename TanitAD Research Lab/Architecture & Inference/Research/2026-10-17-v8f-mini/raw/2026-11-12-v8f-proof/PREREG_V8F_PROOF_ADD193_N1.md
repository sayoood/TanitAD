# ADD193 note N1 — the box-2 program tree (2026-12-15, before any arm trained)

No rule of the card changes. Only where the program files sit on box 2 changes.

* The card names `D:/tanitad/stopperc/repo` (commit 3e264bbf, 69 members). That tree holds no `taniteval/tools/t1_eval.py`, which `v8f_t1_eval.py` loads from its own tree to summarise a dump. The first r1 dump wrote all 141 episode files and then stopped at that step (rc 1, FileNotFoundError).
* The chain now uses `D:/tanitad/a193/tree`: 881 files at the same commit 3e264bbf, read blob by blob from the mirror (`mk_tree_tar.py`): the 69 stopperc members plus `stack/tanitad`, `stack/scripts`, `taniteval/taniteval`, `taniteval/tools`, `taniteval/adapters`. Step A checks every one of the 881 sha256 (`tree_a193.tar.sha256list`), the 69 members against stopperc's `tree_manifest.json`, and the four pins. `t1_eval.py` sha256 1f558f3c.
* A second fix in the same restart: the r1 read runs `hierrep_read.py` without `-I`, because `-I` drops the PYTHONPATH that carries `taniteval`.
* The step-A done file is `state/A2`, so the earlier step A on the old tree does not count.
