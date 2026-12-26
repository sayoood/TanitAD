# MM check of the S3 pin-closing tool (2026-12-13, MM 4a3d05)

Run on the dev box, CPU only, in the MM's own export of `8de223e7`. MEASURED. "open" = no pin set; "none" = card sealed, nothing admitted; "r10bev" = card sealed, R10-BEV admitted.

| state | test file | result |
|---|---|---|
| open | `test_r10_s3_gate.py` | 98 passed, 1 skipped |
| open | `test_build_r10s3_argv.py` | 32 passed, 1 skipped |
| open | `test_r10s3_prelaunch.py` | 90 passed |
| open | `test_s3_premises.py` | 34 passed, 1 skipped |
| open | `test_close_s3_pins.py` | 21 passed |
| none | `test_r10_s3_gate.py` | 98 passed, 1 skipped |
| none | `test_build_r10s3_argv.py` | 33 passed |
| none | `test_r10s3_prelaunch.py` | 90 passed |
| none | `test_s3_premises.py` | 34 passed, 1 skipped |
| none | `test_close_s3_pins.py` | 21 passed |
| r10bev | `test_r10_s3_gate.py` | 98 passed, 1 skipped |
| r10bev | `test_build_r10s3_argv.py` | 33 passed |
| r10bev | `test_r10s3_prelaunch.py` | 90 passed |
| r10bev | `test_s3_premises.py` | 34 passed, 1 skipped |
| r10bev | `test_close_s3_pins.py` | 21 passed |

* On the real draft card the tool refused (UNSEALED) and left every pin unchanged.
* A second run on filled pins changed nothing.
* Still open in both filled states, by design: the PI's cost cap.

## Deliberate breaks
| break | result |
|---|---|
| manifest F dose 19.8 -> 19.9 [r10bev] | caught |
| manifest H edited [none] | caught |
| premises const md5 != gate [none] | caught |
| gate str md5 reset to None after closing [none] | caught |
| tool: seal sha not compared [open] | caught |
| tool: DRAFT accepted [open] | caught |
| tool: dose bounds not checked [open] | caught |
| tool: filled pin overwritten [open] | caught |
| tool: dry run writes [open] | caught |
| tool: NOT SEALED accepted [open] | caught |
| tool: output not utf-8 [open] | caught |
| tool: premises md5 not written [open] | caught |
| tool: missing dose accepted [open] | caught |

## MM fix
The tool printed in the console code page (cp1252) while its callers read UTF-8. A card title with a special character could stop it half-way through writing. UTF-8 is now forced, and four tests cover it.

## Not shown
G-LIVE and G-SUITE on the launch commit. They run at the mint.
