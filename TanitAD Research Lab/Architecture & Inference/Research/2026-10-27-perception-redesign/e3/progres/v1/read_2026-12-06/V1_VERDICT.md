# V1 verdict: V1-M

Reading: O2 signature or TS-D worse than TS-S on ade_m, and TS-S lowers FD.

V2 form: PR-S scalar-only (a PI question, section 7).  Go to Thor (V0 flags {'go_w1': True, 'go_w5': True}): True.

| clause | value |
|---|---|
| TS-D_FD_lower_than_E3_both_seeds | False |
| TS-S_FD_lower_than_E3_both_seeds | True |
| TS-D_ade_not_separated_worse_than_TS-S | False |
| TS-D_ade_separated_worse_than_TS-S_any_seed | True |
| O2_signature | True |
| O2_mean_drop | 0.44017669580941865 |
| O2_bar | 0.2 |
| K-DER_valid | True |

Estimator: paired episode-cluster bootstrap (B 2000, seed 0) via the sealed readers; answers another draw of EPISODES only.  Tier: T1 self-action open loop on logged eval139 frames (not driving performance).  Seeds ['0', '1'] (never pooled).
