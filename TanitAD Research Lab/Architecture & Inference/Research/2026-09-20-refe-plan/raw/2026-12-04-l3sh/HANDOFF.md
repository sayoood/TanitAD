# HANDOFF L3-SH on Level 2 (drafting agent, 2026-12-04)

State: `PREREG_L3SH_L2.md` is a DRAFT (not frozen). Code + 13/13 synthetic tests (CPU) done. No Level 2 / navtest number was read. `F:/l2_run` untouched. Nothing staged in git (all under `E:/Projects/TanitAD-artifacts/l3sh/`).

## MM: check before freezing
1. Open choices flagged in the card: nested bar (sec 3.3, "point > 0 + guard", PASS-CV null rate ~10 % on synthetic noise, 3/30); the 25 % EP-share threshold for EP-HEAD-L2 (sec 5); P2 = 2*max(F_L2, 0.1158); R2 (L2_s1 replicate) added.
2. Level 2 ADOPT text quoted in sec 2 is from `PREREG_LEVEL2.md` outcome 6; `trigger()` expects `read_L2.json` keys `outcome` (first token ADOPT) and `run_stamp` (starts VALID). Confirm against the real reader's output once it exists.
3. Unverified from code: real pool `props8` key exists in EVERY npz (spot-checked 1 parent + 1 x150 file only; the loader raises KeyError otherwise). The Level 2 dump keys `logits_s0/k_s0/logits_s1/k_s1/k_ship/token` are read from `l2_select.py` source, not from a real dump. `l3sh_read.py` CLI never ran on real data (`read_core` is tested).
4. Tau grid vs L2's q range (sec 3.5): unknowable until the OOF exists; CTRL-COVER prints it.
5. Freeze: `sha256sum PREREG_L3SH_L2.md CODE.sha256 > PREREG_L3SH_L2.sha256`; re-run tests; regenerate `CODE.sha256` after ANY edit. `frozen_params` also records the l3sh code shas.

## Run commands (only after freeze AND Level 2 read_L2.json = ADOPT; S* = cv_select_s0.json chosen_step)
```
export CUDA_VISIBLE_DEVICES=-1; PY=C:/Users/Admin/venvs/tanitad/Scripts/python.exe; CG="E:/Projects/TanitAD-artifacts/mm/commitlog/cgate.py"
cd E:/Projects/TanitAD-artifacts/l3sh
$PY -B test_l3sh.py                                   # 13/13 first (small)
$PY -I $CG 3000 1800 -- $PY -B l3sh_fit.py --index <level2/build/index_l2/index_l2.csv> --oof-dir <OOF dir> --arm s0 --step S* \
     --cv-select <cv_select_s0.json> --l2-read <read_L2.json> --out-dir <NEW dir>      # rc 0 PASS-CV, 4 NULL-CV/NULL-NESTED, 2 refused, 3 control FAIL
# PASS-CV only: navtest read (no GPU)
$PY -I $CG 3000 1800 -- $PY -B l3sh_read.py --frozen <dir>/FROZEN_PARAMS_L3SH.json --frozen-sha256 <hex of .sha256> --dump <l2_dump.npz> \
     --banked-props E:/Projects/TanitAD/data/refe_navtest/seams/stage2_p5c_c1.proposals.npz --tables <propscore>/full_C1_s0of2.jsonl <propscore>/full_C1_s1of2.jsonl --out L3SH_READ.json --picks-out l3sh_picks.json
```
Confirmation seam (M4, CTRL-T c): `l2_nav_arms.build_arm_files(banked_seam, banked_props, props20, k=<l3sh_picks>, name="l3sh", ...)` (props20 and k from the Level 2 dump), then the chain's step 6 (`level2/navtest/l2_navtest_chain.sh` lines 153-160) with NEW=l3sh, CMP=L2s0, and again CMP=C1. Needs wiring by the MM (not built here).
Non-ADOPT result: run REGRET-L2 (card sec 5) in the same turn; not built here (CPU, on the same OOF table).
Deletions by this agent: the extracted nested tree under `l3sh/epgeom_frozen/TanitAD Research Lab` (empty after flattening) and a scratch e2e fixture in the session scratchpad (and a stray copy under `E:/c/Users/Admin/AppData/Local/Temp/claude/4ac3a056b343bb35`, a path-resolution slip, mine only). Another session's files under `E:/c/...` were left in place.
