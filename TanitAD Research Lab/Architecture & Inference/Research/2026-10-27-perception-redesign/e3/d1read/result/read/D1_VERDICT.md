# D1 early-read verdict: CONTINUE  (D1 vs K2)

RULE (sealed, REFCV9_DESIGN 4.4): **D1 early branch** at stable step 30,000 decayed over 6,000 steps, read on DEV: continue iff D1's map primary and box AP@2 m are ≥ K2's and its sidewalk rate ≤ K2's; else stop the stable phase and diagnose. D1 is a monitor, never a deliverable.

Tier / split: (a),(b) T0 label level, (c) T1 self-action open loop; DEV only.  DEV (eval139 even half, DEV_HOLD_SPLIT.json); HOLD (eval139 odd half) is never read here

| clause | status | tier | estimator | seeds not PASS |
|---|---|---|---|---|
| (a) MAP primary nf_swedge_prec_lv_5_20: D1 >= K2 (point) | **PASS** | T0 (label level) | single-arm point (episode-cluster bootstrap in the eval JSON) | - |
| (b) box AP@2 m head output no NMS: D1 >= K2 (point) | **PASS** | T0 (label level) | single-arm point (episode-cluster bootstrap in the eval JSON) | - |
| (c) planner sidewalk rate S6c-DEV: D1 <= K2 (point), both inference seeds | **PASS** | T1 self-action open loop (S6c-DEV) | point (S6c off_drivable rate) | - |

## inference seed 0
* (a) PASS: nearfield.ci.nf_swedge_prec_lv_5_20.point: D1=0.49543 K2=0.406632 delta=+0.0887978 (higher is better; a tie passes)
  * source eval_d1: F:\refcv9_e3\d1_read_K2DC02\pull\read\EVAL_K2.json sha256 d80b69afd95e8934890cae5d50a37bd9d232230e4951f48f1e891086d6301cc9
  * source eval_k2: F:\refcv9_e3\d1_read_K2DC02\pull\read\EVAL_K0.json sha256 96041529c2bbcadf5523ae8756b7ae0644339c102153a57309b34a6e1b499d03
* (b) PASS: boxes.ap2m_all.point: D1=0.354119 K2=0.326486 delta=+0.0276327 (higher is better; a tie passes)
  * source eval_d1: F:\refcv9_e3\d1_read_K2DC02\pull\read\EVAL_K2.json sha256 d80b69afd95e8934890cae5d50a37bd9d232230e4951f48f1e891086d6301cc9
  * source eval_k2: F:\refcv9_e3\d1_read_K2DC02\pull\read\EVAL_K0.json sha256 96041529c2bbcadf5523ae8756b7ae0644339c102153a57309b34a6e1b499d03
* (c) PASS: S6c-DEV sidewalk (off_drivable) rate: D1=0.171605 K2=0.188889 delta=-0.017284 (lower is better; a tie passes)
  * source s6c_d1: F:\refcv9_e3\d1_read_K2DC02\pull\read\s6c\S6C_K2_s0.json sha256 c57d7b92e6b623c552d600a6e2cde93ddc59b2c63fa2641371637ff9417955bd
  * source s6c_k2: F:\refcv9_e3\d1_read_K2DC02\pull\read\s6c\S6C_K0_s0.json sha256 b4168e332af08ce338a387f9fe49d332e168122e164416d3456e4c42ac9000c0
* FOUR FAMILIES, reported beside the verdict (NOT a clause; T1, paired episode-cluster bootstrap over EPISODES, delta = D1 - K2):
  * LONGITUDINAL: REPORTED (rows 12, separated worse 1, separated better 0)
    - LON_speed_mae_mps: delta(D1-K2)=+0.0027 [-0.0056,0.0109] separated=False better=lower
    - LON_along_mae_m: delta(D1-K2)=+0.0049 [-0.0038,0.0136] separated=False better=lower
    - LON_along_abs_final_m: delta(D1-K2)=+0.013 [-0.005,0.0311] separated=False better=lower
    - LON_speed_within_0p5: delta(D1-K2)=-0.0042 [-0.0115,0.0038] separated=False better=higher
    - LON_accel_mae_mps2: delta(D1-K2)=+0.0092 [-0.0007,0.0188] separated=False better=lower
    - LON_dk_headway_min_m: delta(D1-K2)=+0.0189 [-0.0266,0.0739] separated=False better=higher
    - LON_dk_time_gap_min_s: delta(D1-K2)=+0.0046 [-0.0125,0.0262] separated=False better=higher
    - LON_dk_min_ttc_s: delta(D1-K2)=-0.0507 [-0.3751,0.2232] separated=False better=higher
    - LON_dk_headway_abs_err_m: delta(D1-K2)=+0.0131 [-0.0289,0.0576] separated=False better=lower
    - LON_dk_ttc_viol_rate: delta(D1-K2)=-0.0014 [-0.0051,0] separated=False better=lower
    - LON_dk_lead_viol_at_risk: delta(D1-K2)=+0.0073 [0,0.0159] separated=False better=lower
    - LON_dk_lead_progress_shortfall: delta(D1-K2)=+0.0051 [0.0007,0.0108] separated=True better=lower
  * LATERAL: REPORTED (rows 5, separated worse 0, separated better 0)
    - LAT_heading_mae_deg: delta(D1-K2)=+0.019 [-0.0371,0.0744] separated=False better=lower
    - LAT_curvature_mae_1pm_valid: delta(D1-K2)=+0.0001 [-0.0002,0.0004] separated=False better=lower
    - LAT_yaw_rate_mae_radps_valid: delta(D1-K2)=+0.0002 [-0.0008,0.0013] separated=False better=lower
    - LAT_cross_mae_m: delta(D1-K2)=+0.0043 [-0.0016,0.0111] separated=False better=lower
    - LAT_cross_abs_final_m: delta(D1-K2)=+0.0107 [-0.002,0.0256] separated=False better=lower
  * TACTICAL: REPORTED (rows 3, separated worse 1, separated better 0)
    - TAC_traj_lat_correct: delta(D1-K2)=-0.0058 [-0.0113,-0.0008] separated=True better=higher
    - TAC_traj_lon_correct: delta(D1-K2)=+0.0004 [-0.0104,0.0113] separated=False better=higher
    - TAC_traj_man5_correct: delta(D1-K2)=-0.0088 [-0.02,0.0029] separated=False better=higher
  * STRATEGIC: NOT-SUPPLIED -- NOT-SUPPLIED: the families input carried no STRATEGIC rows (never a pass, never omitted); the strategic numbers are computed by taniteval/tools/openloop_suite.py:943 (_strategic_block: the route head vs the v2.1 route label under nav true / shuffled / zero; headline at :1140) and taniteval/tools/refcv3_arm.py:2646 (_navcomp_row) and are not yet paired {delta, lo, hi, separated, better} rows, so none reach this reader; reported BESIDE clause (d), outside it.
  * families source: F:\refcv9_e3\d1_read_K2DC02\pull\read\families_s0.json sha256 e4f3d89d02c6ddbbe9873fb110e9c5af9d1e5a9f61027fb4bea9bea3d230048c

## inference seed 1
* (a) PASS: nearfield.ci.nf_swedge_prec_lv_5_20.point: D1=0.49543 K2=0.406632 delta=+0.0887978 (higher is better; a tie passes)
  * source eval_d1: F:\refcv9_e3\d1_read_K2DC02\pull\read\EVAL_K2.json sha256 d80b69afd95e8934890cae5d50a37bd9d232230e4951f48f1e891086d6301cc9
  * source eval_k2: F:\refcv9_e3\d1_read_K2DC02\pull\read\EVAL_K0.json sha256 96041529c2bbcadf5523ae8756b7ae0644339c102153a57309b34a6e1b499d03
* (b) PASS: boxes.ap2m_all.point: D1=0.354119 K2=0.326486 delta=+0.0276327 (higher is better; a tie passes)
  * source eval_d1: F:\refcv9_e3\d1_read_K2DC02\pull\read\EVAL_K2.json sha256 d80b69afd95e8934890cae5d50a37bd9d232230e4951f48f1e891086d6301cc9
  * source eval_k2: F:\refcv9_e3\d1_read_K2DC02\pull\read\EVAL_K0.json sha256 96041529c2bbcadf5523ae8756b7ae0644339c102153a57309b34a6e1b499d03
* (c) PASS: S6c-DEV sidewalk (off_drivable) rate: D1=0.165432 K2=0.190741 delta=-0.0253086 (lower is better; a tie passes)
  * source s6c_d1: F:\refcv9_e3\d1_read_K2DC02\pull\read\s6c\S6C_K2_s1.json sha256 0078a47afe2b81928f8bd59daee19b09121c84840274575135c4ca6f055c2b59
  * source s6c_k2: F:\refcv9_e3\d1_read_K2DC02\pull\read\s6c\S6C_K0_s1.json sha256 b9f82fce2dc3105bc6d54707c876b675243ab4cf73e7cd3dfc04ae072675b958
* FOUR FAMILIES, reported beside the verdict (NOT a clause; T1, paired episode-cluster bootstrap over EPISODES, delta = D1 - K2):
  * LONGITUDINAL: REPORTED (rows 12, separated worse 0, separated better 0)
    - LON_speed_mae_mps: delta(D1-K2)=+0.0024 [-0.0072,0.0123] separated=False better=lower
    - LON_along_mae_m: delta(D1-K2)=+0.0044 [-0.0051,0.0144] separated=False better=lower
    - LON_along_abs_final_m: delta(D1-K2)=+0.0123 [-0.009,0.0343] separated=False better=lower
    - LON_speed_within_0p5: delta(D1-K2)=-0.003 [-0.0117,0.006] separated=False better=higher
    - LON_accel_mae_mps2: delta(D1-K2)=+0.0092 [-0.0021,0.0201] separated=False better=lower
    - LON_dk_headway_min_m: delta(D1-K2)=+0.0172 [-0.0192,0.0587] separated=False better=higher
    - LON_dk_time_gap_min_s: delta(D1-K2)=-0.0019 [-0.0129,0.0098] separated=False better=higher
    - LON_dk_min_ttc_s: delta(D1-K2)=-0.0302 [-0.3109,0.2144] separated=False better=higher
    - LON_dk_headway_abs_err_m: delta(D1-K2)=+0.0033 [-0.0286,0.0361] separated=False better=lower
    - LON_dk_ttc_viol_rate: delta(D1-K2)=-0.0028 [-0.0099,0] separated=False better=lower
    - LON_dk_lead_viol_at_risk: delta(D1-K2)=-0.0018 [-0.0092,0.0067] separated=False better=lower
    - LON_dk_lead_progress_shortfall: delta(D1-K2)=+0.0018 [-0.0026,0.006] separated=False better=lower
  * LATERAL: REPORTED (rows 5, separated worse 0, separated better 0)
    - LAT_heading_mae_deg: delta(D1-K2)=+0.0261 [-0.0322,0.0855] separated=False better=lower
    - LAT_curvature_mae_1pm_valid: delta(D1-K2)=+0.0002 [-0.0002,0.0005] separated=False better=lower
    - LAT_yaw_rate_mae_radps_valid: delta(D1-K2)=+0.0002 [-0.0009,0.0014] separated=False better=lower
    - LAT_cross_mae_m: delta(D1-K2)=+0.0041 [-0.002,0.0107] separated=False better=lower
    - LAT_cross_abs_final_m: delta(D1-K2)=+0.0093 [-0.0037,0.0236] separated=False better=lower
  * TACTICAL: REPORTED (rows 3, separated worse 2, separated better 0)
    - TAC_traj_lat_correct: delta(D1-K2)=-0.0079 [-0.0142,-0.0017] separated=True better=higher
    - TAC_traj_lon_correct: delta(D1-K2)=-0.0046 [-0.0171,0.0071] separated=False better=higher
    - TAC_traj_man5_correct: delta(D1-K2)=-0.0134 [-0.0251,-0.0013] separated=True better=higher
  * STRATEGIC: NOT-SUPPLIED -- NOT-SUPPLIED: the families input carried no STRATEGIC rows (never a pass, never omitted); the strategic numbers are computed by taniteval/tools/openloop_suite.py:943 (_strategic_block: the route head vs the v2.1 route label under nav true / shuffled / zero; headline at :1140) and taniteval/tools/refcv3_arm.py:2646 (_navcomp_row) and are not yet paired {delta, lo, hi, separated, better} rows, so none reach this reader; reported BESIDE clause (d), outside it.
  * families source: F:\refcv9_e3\d1_read_K2DC02\pull\read\families_s1.json sha256 137042c1d4155fde8259693fe5c86d185c39bfd85c3cdbf6f5871505c973bdf0

STRATEGIC: REPORT-ONLY: the strategic layer was switched back on by the PI on 2026-11-16 and is reported in full; clause (d) was pre-registered over LONGITUDINAL / LATERAL / TACTICAL and stays exactly that (PREREG_K2DC02CL_2026-11-22 section 1, 'unchanged'), so STRATEGIC rows are shown BESIDE the rule and never enter clauses (a)-(e); never a pass, never omitted.
Caveat: H-ESTIM-SEED-1: the paired family intervals answer another draw of EPISODES only, not another TRAINING run and not another inference draw; D1 and K2 are ONE training run each.  Clauses (a)-(c) are point comparisons by the sealed rule; the families are reported beside them and are not a clause.
