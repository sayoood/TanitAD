# POD_MINT: minting `refe_level3_s0red` and `refe_level3_s1` ON THE POD (prepared 2026-12-04, NOT executed)

Script: `landprep/pod_mint.sh` (copy it to the pod; `REPO_URL` = the public https clone URL). Everything below is MEASURED from the source of the tip
`b871e5e6` + the staged patch, or from a pod dry-run in `/workspace/refe/gateprep/` unless marked UNVERIFIED.

## 1. How the gate binds a token (launch_gate.py / gate_token.py, read from source)
- `mint` signs `binding = {profile, commit, tree_sha256, argv_sha256}` + `argv` (verbatim) + `data` (sha256 of every `--index --ckpt --calib-table`, `l3_gate.DATA_FLAGS`) with HMAC-SHA256.
- `tree_sha256` = digest of `{relpath: sha256}` over `refe/ code/ splits/` under `--pkg` (suffix .py .sh .yaml .yml .json .txt .patch, no `__pycache__`; `gate_token.tree_manifest`).
- `commit`: with no git on the pod, a `SHIP_MANIFEST.json` in the pkg root carries it (`launch_gate.py ship-manifest`: proves every tree file equals its blob at that commit). `finalize` then refuses unless the pod tree == manifest `files`.
- KEY: `~/.config/tanitad/launch_gate.key` (`gate_token.default_key_file`), 32 random bytes, hex, mode 0600, created by the FIRST `run` / `suite-prerun` on the host (`load_key(create=True)`), refused inside the pkg. **No key exists on the pod yet** (`ls ~/.config/tanitad` = absent, 2026-12-04). Per-host: a token from another host does not verify.
- `verify_token` (called by `l3_train.require_token` at EVERY launch of the trainer, `HERE.parent` as pkg, key `load_key(None, create=False)` = the SAME default path, `TANITAD_GATE_KEY_FILE` must therefore stay unset in the chain's env): HMAC ok, verdict PASS, profile == `l3_gate.profile_name_for_argv(argv)` (from `--seed/--arms`), argv byte-equal to the token's, tree digest of `HERE.parent` == token's, data sha256s re-measured equal. No expiry.

## 2. Consequences for the pod layout (these change the chain)
1. **The trainer must run from `<PKG>/refe/l3_train.py`.** `require_token` measures `HERE.parent`; a trainer in `/workspace/refe/code/` measures `/workspace/refe/` (its `code/` = the flat pod copy, no `refe/`), a different tree from any commit-bound pkg. Fix = `CODE=$PKG/refe` (chain v2).
2. **Two tokens, two files.** Seed 0 runs `--arms s0,red` (profile `refe_level3_s0red`), seed 1 runs `--arms s1` (profile `refe_level3_s1`). The shipped chain passes ONE `LAUNCH_TOKEN.json` to both, so seed 1 would be REFUSED on the profile. Chain v2: `LAUNCH_TOKEN.json` (seed 0) + `LAUNCH_TOKEN_S1.json` (seed 1), checked when each seed starts.
3. `landprep/l3_chain.v2.sh` (diff: `l3_chain.v2.diff`, 21 lines) does both. The TRAIN argv it prints is **byte-identical** to the shipped chain's (sha256 of both DRY outputs = 65f7d75e8a17, measured on the pod).
4. The argv contains `--unit-steps 20 --state-every 10` and `--out /workspace/refe/run/l3_seed<k>`: each unit relaunch uses the SAME argv, so ONE token covers every unit. **Never change UNIT_STEPS / STATE_EVERY after the mint** (a changed value = a different argv = REFUSED). `--out` must be absent/empty at mint (`l3_gate.refusals`), and may be non-empty afterwards (verify does not check it).

## 3. Procedure (all on the pod, as root; MM executes)
```
export REPO_URL=<public https clone url>            # no credential; pod can reach GitHub (measured: git ls-remote ok)
cp landprep/l3_chain.v2.sh /workspace/refe/run/l3_chain.sh     # AFTER the current chain is idle (no unit running); keep the old as l3_chain.v1.sh
cd /workspace/refe/gateprep && ./pod_mint.sh pkg <LANDED_40HEX>   # sparse partial clone -> /workspace/refe/pkg_l3/{refe,code,splits,eval} + SHIP_MANIFEST.json (ZZSHIP_OK ~4 s)
./pod_mint.sh suite s0red ; ./pod_mint.sh suite s1                # optional, CPU, G-SUITE pre-run evidence (see section 5 for cost)
CONFIRM_MINT=yes ./pod_mint.sh mint s0red                         # -> /workspace/refe/run/LAUNCH_TOKEN.json   (only on PASS)
./pod_mint.sh verify s0red                                        # expect ZZGATE-MATCHZZ
CONFIRM_MINT=yes ./pod_mint.sh mint s1   ;  ./pod_mint.sh verify s1   # -> LAUNCH_TOKEN_S1.json  (later; or now, same pkg)
```
- `PKG=/workspace/refe/pkg_l3` must NOT change between mint and the last unit (tree digest). Nothing writes into it except `__pycache__` (skipped by `tree_manifest`). pytest/ G-SUITE run with cwd = `pkg/refe`: the dry-run measured whether they add tracked-suffix files (see RESULTS in LAND_PLAN / HANDOFF).
- Data manifests: `--index /workspace/refe/index_l3_pod.csv`, `--ckpt /workspace/refe/ckpt/p5c/c1/model_final.pt` (1.3 GB, hash ~1.4 s), `--calib-table /workspace/refe/smoke/calib_table_564.json`; these files must be unchanged at every unit.
- The key is never printed or copied; `mint` only prints its octal mode.
- The chain's GATE stage only tests that `LAUNCH_TOKEN.json` EXISTS; the real verification is `l3_train.require_token` inside every unit (an invalid token = `REFUSED` rc != 0 = `CHAIN.FAILED`).

## 4. Dry-run results on the pod (no token minted, scratch key `/workspace/refe/gateprep/dry.key`, scratch `--out`)
See `landprep/HANDOFF.md` (live numbers) and LAND_PLAN.md section 4. Headlines are repeated in the hand-back.

## 5. What a mint costs (CPU, ESTIMATED from the dry-run, see HANDOFF)
G-HYG + G-DVB: seconds. G-LIVE + G-EVAL: one CPU smoke (2 real steps of 12 LoRA-trunk models). G-CKPT: THREE more CPU runs (4 + 4 + 2 steps). G-SUITE: ~ the 6 scripts of `l3_gate.SUITE`. The CPU step time on this pod is the dominant number: see HANDOFF.
