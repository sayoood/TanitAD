# ARMS_ADD157 — argv deltas and expectation strings (card PREREG_V8F_PROOF_ADD157 section 4, note N1). Not a launch kit: no token, no job spec.

Base argv: RH's stage-B template (`F:/TanitAD-scratch/rollhist/build/b2/tmpl/U_s<b>.B.tmpl.json`) with `--init-ckpt RH_s<b>/ckpt_last.pt`, `--steps 3000`, the trainer of `tree_patch/` (sha256 72d85ede…).
Every arm, DAgger OFF: replace `--dagger-p 0.1` by `--dagger-p 0` and DROP `--dagger-bank`, `--dagger-bank-sha256`, `--dagger-seed` (bad_dagger refuses a bank or seed declared while p is 0). K-B2 is never reached (note N1).

| arm | base / --seed | added flags |
|---|---|---|
| C0R0 | RH_s0 / 0; RH_s1 / 1 | none |
| C1R0 | same | `--w-act-cons 0.0001 --act-cons-probe <P_b> --act-cons-probe-sha256 <S_b>` |
| C0R1 | same | `--wm-rollout-k <R1>` (ADD156's outcome, card section 4) |
| C1R1 | same | both of the above |
| C0R0b | RH_s0 / 100 | none |
| NEG | RH_s0 / 0 | `--wm-rollout-k <R1> --w-act-cons 0.0001 --act-cons-probe <P_0_NEG> --act-cons-probe-sha256 <S_0_NEG>` |

Probes: `probe/PROBE_RH_s<b>.pt` and `probe/PROBE_RH_s0_NEG.pt` with sidecar json (`sha256`, `neg_sha256`); write the shas into the build note BEFORE the first arm (card section 3).

Expectation strings (selfcheck.json `levers.*`, C1 arms and NEG): `levers.w_act_cons=0.0001 levers.act_cons_max=1.5 levers.act_cons_probe_sha256=<S> levers.probe_base_sha256=<RH_s<b> sha256> levers.dagger_p=0`; plus `act_cons_probe.pass=true`, `act_cons_probe.grad_abs_sum_elsewhere=0.0`, `act_cons_probe.control_all_invalid_term=0.0`, `act_cons_probe.n_valid>0`. C0 arms: `levers.dagger_p=0` and NO `act_cons_probe` / `levers.w_act_cons` key. R1 arms: ADD156's `levers.wm_ladder_readback` strings.
Train log (C1 / NEG): keys `act_cons`, `act_cons_n` every logged step; summary `w_act_cons`, `act_cons_probe_sha256`, `act_cons_n_valid` > 0.
