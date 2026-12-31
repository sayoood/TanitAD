# R10-WPS navtest read (DIAGNOSTIC, not a verdict on the idea): every separated-worse row (for the PI)

R10-WPS minus A1X-C, both at EMA 21,837, both rolled and scored on Thor, 12,146 navtest scenes, non-reactive PDM simulation (T1-family), one training seed, two inference seeds. The run was stopped by the PI ("1 stop"); its loss share was 0.190 against the sealed band 0.05 to 0.15.
Official outcome: **INVALID-DOSE**, not presentable as a lever verdict. Estimator: paired log-cluster bootstrap (B 2000, 136 logs), log AND drive level for the score rows.

| row | seed 0 | seed 1 | n |
|---|---|---|---|
| **time-to-collision, all scenes (a deciding row)** | -0.264 (not separated) | **-0.469 [-0.758, -0.203]** | 12,146 |
| time-to-collision, straight through a junction | -0.747 [-1.292, -0.247] | -0.969 [-1.518, -0.458] | 3,613 |
| time-to-collision, lane change to the right | -5.031 [-10.27, -0.61] | -4.402 [-8.57, -0.63] | 159 |
| time-to-collision, light not red | -1.852 [-3.471, -0.356] | -1.482 [-2.873, -0.202] | 540 |
| time-to-collision, lead leaving | -1.137 [-2.13, -0.28] | not separated | 1,143 |
| PDMS, lane change to the right | not separated | -2.945 [-5.928, -0.496] | 159 |
| progress, lane change to the right | not separated | -1.911 [-4.229, -0.114] | 159 |
| ADE / FDE | +0.009 m / +0.030 m | not separated / +0.019 m | 12,146 |
| cross-track error | +0.0055 m | not separated | 12,146 |
| heading error | +0.082 deg | +0.062 deg | 12,102 |
| yaw-rate error (masked and unmasked) | +0.0008 rad/s | +0.0006 rad/s | 11,963 |
| curvature error | +0.0003 1/m | +0.0003 1/m | 11,963 |
| tactical: lateral manoeuvre correct | -0.0056 | -0.0043 | 12,146 |
| tactical: longitudinal manoeuvre correct | not separated | -0.0040 | 12,146 |
| strategic: 4 s endpoint error / heading error | +0.030 m / +0.0045 rad | +0.019 m / +0.0035 rad | 12,146 |

PDMS 83.778 / 83.753 vs 84.079 / 84.030 (-0.302 / -0.277, not separated). Nothing is separated better at both seeds. Distance keeping: UNAVAILABLE, no lead-agent track on the NAVSIM bridge.
The signed sideways offset at 4 s moves from -0.002 / -0.011 m to -0.034 / -0.036 m.
