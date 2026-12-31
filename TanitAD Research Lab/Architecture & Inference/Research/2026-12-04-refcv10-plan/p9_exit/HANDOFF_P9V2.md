# HANDOFF P9-EXIT-V2 (2026-12-06): label build DONE, bars read, wiring NOT started

Seal sha256 2bbd670b8d7a0f26420178f60908607d90d78c90c7d662b3066e5d5859939efc (PREREG_P9_EXIT_V2.md, sealed before any v2 output).
Result: V1, V2, V4, V5, V6, V7 PASS; V3 MISS (1 item, old-FOLLOW share); X1 MISS (R clip rate 0.547 < 0.60; ceiling 0.602); X2 MISS (pre-roll inside clip 0.419).
Eval set: E-A 0 clips; E-B 239 event clips of 470 outside clips with pixels+ego (yield 0.51: mostly bends, a proxy). No download needed for 470.
Full record: P9_V2_BUILD.md. Patch stores (NOT in git, local only): C:/Users/Admin/p9v2_work/out/ exit_nav_patch_v2_{train4572,eval139}.npz and exit_eval_outside_v2.npz (+ .md5).
Next steps (MM): (1) land the 6 package files + test; bank the 3 npz (md5 in the counts JSON). (2) PI decision: run EXIT-V2-ON/OFF + replicate (needs wiring hops, GPU go), and/or prereg EXIT-GEOM with a shape test. (3) pre-roll is structurally truncated on 36 of 86 events.
Re-run: python build_exit_nav_labels_v2.py --split train4572 (needs E:/refcv8_eval_kit v9 release). Eval census rebuild: exit_v2_eval_set_census.py writes the clip list locally, then --eval-outside --clip-list <it>.
Deleted (mine): tmp_pt 101 KB, tmp_rep1/2 145 KB each, four *_LOCAL_ONLY.json clip-id lists 736 KB total (re-creatable by exit_v2_eval_set_census.py).
