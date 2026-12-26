# RUNBOOK_CLOSE_S3 -- from "R10-BEV read verdict known" to "commit ready for the suite"

Tool: `FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-12-13-r10s3-close-pins/close_s3_pins.py` (tests: `tests/test_close_s3_pins.py`, 17 tests, run in the repo tree). Rehearsed 2026-12-13 on a copy of tip 66b2744a for both outcomes (see REPORT_REHEARSAL.md). Dev box, CPU only. The MM lands; this tool never commits, never mints a token, never writes a go / cost-approval file.

## 0. Inputs the MM must hold (the tool refuses without them)

| input | source | refusal if wrong |
|---|---|---|
| outcome `none` or `r10bev` | R10-BEV navtest read verdict | BAD-ADMITTED |
| dose (only if `r10bev`) | R10-BEV's TIME-MEAN weight in effect from 12,478 to 21,837 (`2026-12-05-r10bev-build/dose-noise/mean_dose.py`, 3 significant digits; the S3 card's rule since 2026-12-14, not the weight at 21,837; the comments in `launch_gate.py` / `build_r10s3_argv.py` that still say "at step 21,837" are text only and are corrected in the pins commit), must lie in the sealed clamp [16.5, 23.1] (`_R10B_DOSE_CAL["bounds"]`) | DOSE-MISSING / DOSE-SUPERFLUOUS / DOSE-BOUNDS |
| the SEALED card | `PREREG_R10S3.md` with its first line saying SEALED (not DRAFT / NOT SEALED) and `PREREG_R10S3.sha256` beside it (`<sha256>  PREREG_R10S3.md`) | UNSEALED (also if the card was edited after the sha256 was written) |
| `--str-labels-md5`, `--hier-const-md5` | `md5sum` of the two WP10 stores on Thor (`r10_str` zip, `r10_hier_const.json`) | BAD-MD5 (32 lowercase hex) |
| `--cost-cap` | the PI, BEFORE this commit (`D-S3-COSTCAP-ORDER-1`). The tool accepts a run without it (the pin stays open), but then the kit refuses `gate`, and adding it later is a new commit that needs the suite again | BAD-COST-CAP |

## 0a. Seal the card first (one command; the card is seal-ready since 2026-12-14, `D-S3-CARD-READY-1`)

```bash
$PY $TOOL/seal_s3_card.py --draft $T/FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-12-11-r10s3-prereg/PREREG_R10S3.md --out-dir <dir> --date <YYYY-MM-DD> --admitted none|r10bev [--dose r10bev=19.0] \
    --read-outcome r10bev=<outcome> --read-outcome r10wps=<outcome> --str-labels-md5 <md5> --hier-const-md5 <md5> --xtac-a1 <X-TACK outcome> \
    --read-kit $T/FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-12-07-r10-arm-read/code/r10_s3.py
```
It writes the sealed card + `.sha256`, fills only the rows the draft names as open, and refuses a lever whose own read is not PASS. R10-BEV's fixed weight, if admitted: **19.0** (`mean_dose.py`, 2026-12-14). Copy both files over the draft, then step 1. `--read-kit` writes the card's sha256 into `r10_s3.CARD_SEALED_SHA256` (without it no S3 number is presentable): land that file with the card. The Thor S3 read kit
needs the same two files as `s3/PREREG_R10S3.md` and `s3/PREREG_R10S3.sha256.txt`.

## 1. Close (work in a clean checkout of the tip you will land on; `T` = its root)

```bash
T=<clean tree>; PY=C:/Users/Admin/venvs/tanitad/Scripts/python.exe
TOOL=$T/FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-12-13-r10s3-close-pins
export CUDA_VISIBLE_DEVICES=-1 PYTHONPATH=$(cygpath -w $T/stack)
# 1a. plan only: prints every pin as OPEN->value or SAME, writes nothing
$PY $TOOL/close_s3_pins.py --tree $T --admitted none --prereg <sealed card> --str-labels-md5 <md5> --hier-const-md5 <md5> --dry-run
# 1b. close, outcome NONE
$PY $TOOL/close_s3_pins.py --tree $T --admitted none --prereg <sealed card> --str-labels-md5 <md5> --hier-const-md5 <md5> [--cost-cap <s/step>]
# 1b'. close, outcome R10BEV
$PY $TOOL/close_s3_pins.py --tree $T --admitted r10bev --dose r10bev=<w> --prereg <sealed card> --str-labels-md5 <md5> --hier-const-md5 <md5> [--cost-cap <s/step>]
```
Exit 0 prints the pins, the two `WROTE ...nt-r10s3{h,f}-s0.argv.json`, `CHECK silent (rc 0)` and `STILL-OPEN {...}`. Exit 2 = `REFUSED[<code>]` and NOTHING was written. A second identical call is a no-op (`SAME`).

## 2. Land the edited tests (they pin the OPEN state in the unedited form) -- BEFORE step 1b

Land the four edited test files at their repo paths (`stack/tests/test_r10_s3_gate.py`, `test_build_r10s3_argv.py`, `test_r10s3_prelaunch.py`, `FlyWheels/.../2026-12-11-s3fam/tests/test_s3_premises.py`): they pass in the open state AND both filled states (REPORT_REHEARSAL.md). Unedited, they go red in a filled state.

## 3. Suite, one file at a time (each its own process; ONE `--basetemp`, emptied after each file)

Files: every test that references `launch_gate`, `build_r10s3_argv`, `r10s3_prelaunch`, `r10_s3*`, `s3_premises` (list: `REPORT_REHEARSAL.md`). Minimum set for the pins: `test_r10_s3_gate.py`, `test_build_r10s3_argv.py`, `test_r10s3_prelaunch.py`, `test_s3_premises.py`, `test_close_s3_pins.py`, `test_launch_gate.py`. Pin edit moves profile fingerprints: also run every `test_launch_gate*.py`.

## 4. Dry runs (runbook sec. 5 of RUNBOOK_R10S3_LAUNCH.md), in a tree NAMED `launch_tree_r10s3_<c12>`

Both modes, both arms (`$K --dry-run bind|gate --arm nt-r10s3{h,f}-s0 --code C:/.../launch_tree_r10s3_<c12> ...`, paths in drive form `C:/...`, not `/c/...`). Env for outcome `r10bev` ADDS `R10S3_FILL_R10_BEV_LABELS` and `R10S3_FILL_R10_BEV_LABELS_MD5` (= `launch_gate.R10B_LABELS_MD5`); without them bind REFUSES (FILL-REFUSED). Without `--cost-cap`, `gate` REFUSES on `_R10S3_COST_CAP` (the PI). With every pin closed all four dry runs print `ZZNTBIND-DRYOKZZ` / `ZZNTGATE-DRYOKZZ`; what is left refuses on Thor only (REPORT_REHEARSAL.md sec. 3).

## 5. Commit ready

`git status` shows exactly: `stack/scripts/launch_gate.py`, `.../2026-12-11-s3fam/code/s3_premises.py`, the two `stack/ops/runs.d/nt-r10s3{h,f}-s0.argv.json` (NEW), the edited tests, the sealed card + `.sha256`. Land with `land.sh` / `scoped_commit.py` (never `git add -A`); then G-SUITE-PINNED per RUNBOOK_R10S3_LAUNCH.md sec. 2.
