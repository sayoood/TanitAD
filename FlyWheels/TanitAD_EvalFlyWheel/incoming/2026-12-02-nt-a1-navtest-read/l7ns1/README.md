# L7-NS-1 kit (q tap + Stage A read), CPU-tested only
Implements `PREREG_L7NS1_QRERANK.md` (sealed, untouched) on top of the landed L7-NS-0 kit (`../l7ns0_build/code/l7ns0_rerank.py`, imported, unedited) and the unchanged E-NS-HEAD dumper
(`../fanhead_build/code/fan_dump.py`, imported, byte-identical, sha256 pinned by a test and by the pod runner). **Read BUILD_NOTES.md section 1 first: the prereg names `conf_head`; on A1 the head that scores
`refined_logits` is the LAST CASCADE head plus graft terms, which changes what Q1 can mean.**

| file | what |
|---|---|
| `code/fan_dump_q.py` | pod: `fan_dump.main` with its `FanDumper` replaced by a subclass that adds a read-only forward hook on `decoder.cascade.conf_heads[-1]`; writes `fan_<arm>.npz` (unchanged code path) + `q_<arm>.npz` (`token seed q[U,149,d] refined_logits conf_pre`) + `fan_dump_q_record.json` |
| `code/q_identity.py` | Q1 / Q1-MUT (`Q1.json`): the checkpoint's head applied to the dumped q vs `refined_logits` (strict) and vs `conf_pre` (pre-graft); gating form `--form strict|pre_graft` |
| `code/q_roll_identity.py` | Q2 (`Q2.json`): new fan vs banked `fan_R8_LEGAL{,_s1}.npz`, bit-exact on `sel_idx anchor_traj refined_logits sel_score`; `--mutate` red arm; `--subset-ok` for the smoke |
| `code/l7ns1_rerank.py` | the read: 23 sealed features + `q_000..` ; C1 (amended) .. C5 + Q1 + Q2 + Q3 before the outcome; beside: paired G1-G0 vs L7-NS-0 picks, q-only ablation, per-subscore gaps, captured share; `--smoke` |
| `code/synth_q.py` | SYNTHETIC q (carries a `synthetic` key; refused outside `--smoke`) + fit-time sizing |
| `pod/roll_q.sh` `pod/pod_l7ns1_q.sh` `pod/l7ns1_chain.sh` `pod/pod_l7ns1_fam.sh` | pod: roll, runner (smoke -> rolls -> Q2 -> Q1), race-safe priority chain, families beside |
| `tests/` (+`pytest.ini`) | 38 tests, `python -m pytest -q --basetemp=<dir inside the build> tests` (~110 s) |
| `ship/l7ns1/` | the flat kit dir to copy to `/workspace/r8ns/x2x3kit/l7ns1/` (md5 list `ship_md5.txt`) |

## How the MM runs it
1. **Ship** `ship/l7ns1/*` to `/workspace/r8ns/x2x3kit/l7ns1/` (flat). The pod's `/workspace/r8ns/x2x3kit/fanhead/fan_dump.py` must be the E-NS-HEAD one (the runner refuses otherwise). Write `$NTD/GO_L7NS1.txt`.
   Dev-box inputs already in the build: `inputs/config.json` (md5 pinned in the runner against `/home/nvidia/r8ns/ckpt/config.json`).
2. **Dry**: `bash /workspace/r8ns/x2x3kit/l7ns1/pod_l7ns1_q.sh --dry` (commands + refusals, no execution) and `bash .../l7ns1_chain.sh --dry`.
   (UNVERIFIED on the pod: `pod_common.sh` was not available to the build; the helper calls `pc_args pc_do pc_assert_grep pc_emit pc_need refuse stage_done stage_mark pc_end pc_shim pc_gpu_info` are used exactly as in `pod_fanhead.sh` / `pod_gatek.sh`.)
3. **Chain**: `nohup setsid bash /workspace/r8ns/x2x3kit/l7ns1/l7ns1_chain.sh > /home/nvidia/r8ns/nt/x2x3/l7ns1_chain.out 2>&1 < /dev/null &`
   Waits for `nt_stage/pod_gatek.roll_4.done`, writes a token into `PRIORITY_refcv9`, waits for no GPU compute app (<= 30 min, else `ZZL7CHAIN_GPU_BUSY`, no launch), runs `pod_l7ns1_q.sh`, releases the file only if the token is still there.
   Or run `pod_l7ns1_q.sh` directly under your own GPU protocol. The SMOKE (20 tokens) comes first and stops the run on any red (`ZZFAIL_smoke_*`, `ZZREFUSE_*`).
   **If the smoke refuses with "the q tap fired N times"**, the pod model's pass/part pattern differs from the stub's (see BUILD_NOTES 2): read `bridge.log`, then rerun with `QPASSES=` / `QPARTS=` set to the observed pattern. If the smoke's Q1 is RED on strict but `Q1_smoke.json` shows `Q1_pre_graft_pass_all_seeds: true`, the graft terms are non-zero: that is a prereg question (BUILD_NOTES 1), not a pod fault.
4. **Pull** from `/home/nvidia/r8ns/nt/x2x3/l7ns1/`: `roll_l7q12478/bridge/{q_R8_LEGAL.npz, q_R8_LEGAL_s1.npz, fan_R8_LEGAL.npz, fan_R8_LEGAL_s1.npz}`, `Q1.json`, `Q2.json`, `Q2_MUT.json`, `fan_dump_q_record.json`.
   **q size, ESTIMATED**: 2,089 x 149 x d x 4 B = **319 MB per seed at d = 256** (638 MB both seeds; stored uncompressed), plus `conf_pre`/`refined_logits` (1.2 MB each). Fans are the same size as E-NS-HEAD's. d = 256 is the `--size small` decoder width (`refc.py:39` docstring; UNVERIFIED until the dump: `fan_dump_q_record.json` stats.d).
5. **Read** (dev box; python `C:/Users/Admin/venvs/tanitad/Scripts/python.exe`), with `D` = the E-NS-HEAD folder and `P` = the pulled roll dir:
```
python code/l7ns1_rerank.py --fan-s0 $P/fan_R8_LEGAL.npz --fan-s1 $P/fan_R8_LEGAL_s1.npz --q-s0 $P/q_R8_LEGAL.npz --q-s1 $P/q_R8_LEGAL_s1.npz \
  --scores-s0 $D/scores_s0 --scores-s1 $D/scores_s1 --tokens-json ../l7ns0_build/inputs/NAVTRAIN_SAMPLE_TOKENS.json --navsim-ci <taniteval/adapters/navsim_ci.py> \
  --banked-verdict $D/verdict/FANHEAD_VERDICT.json --q1-json Q1.json --q2-json Q2.json --l7ns0-picks ../l7ns0_build/out \
  --prereg PREREG_L7NS1_QRERANK.md --amendment ../l7ns0_build/PREREG_L7NS0_RERANK.AMENDMENT-1.md --out <outdir>
```
   `--smoke` = fold 0, 500 training tokens, Q1/Q2 optional, never an outcome. `--skip-q-only` drops the q-only ablation (20 of the ~65 full-width fits). The read binds `Q1.json` to the q files and `Q2.json` to the fan files by sha256.
   Then copy `picks_train0_s{0,1}.npz` to `$X23/l7ns1/read/` on the pod and run `pod_l7ns1_fam.sh` for the four families (beside).
6. **Fit time** (MEASURED on this 24-core box, one uncapped fold, 1,895 training tokens = 282k rows, d = 256, SYNTHETIC noise q so early stopping may end the fit sooner than on real signal): see BUILD_NOTES 5.

**MM 2026-12-03 -- `PREREG_L7NS1_QRERANK.AMENDMENT-1.md` (landed before any q is dumped):** Q1 gates on the PRE-GRAFT form. `q_identity.py --form` defaults to `pre_graft`, `pod_l7ns1_q.sh` defaults to `Q1FORM=pre_graft`, and `l7ns1_rerank.py` refuses a strict-form Q1.json (pinned in `tests/test_amendment1.py`). The strict form is still computed and reported as a diagnostic. A1 bridge config: pod `/home/nvidia/r8ns/ckpt/config.json`, md5 4ce2c77230dc4e802e78b39ce05af916.
