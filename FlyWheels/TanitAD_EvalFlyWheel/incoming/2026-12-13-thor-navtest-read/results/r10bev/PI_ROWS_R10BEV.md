# R10-BEV navtest read: every separated-worse row (for the PI)

R10-BEV minus A1X-C, both at EMA 21,837, both rolled and scored on Thor, 12,146 navtest scenes, non-reactive PDM simulation (T1-family), one training seed, two inference seeds.
Estimator: paired log-cluster bootstrap (B 2000, 136 logs), a row counts when it is separated at log AND drive level. It answers "another draw of logs", not "another training run".

**Outcome: ADVERSE** (the sealed guard fails on time-to-collision at both inference seeds). Not admitted to S3.

| row | seed | n | change | 95 % interval (logs) | decides? |
|---|---|---|---|---|---|
| **time-to-collision, all scenes** | 0 | 12,146 | -0.403 points | -0.687 to -0.143 | **yes** |
| **time-to-collision, all scenes** | 1 | 12,146 | -0.313 | -0.565 to -0.078 | **yes** |
| time-to-collision, keeping lane | 0 | 7,669 | -0.417 | -0.724 to -0.135 | no |
| PDMS, lane change to the right | 1 | 159 | -2.752 | -5.422 to -0.292 | no |
| collisions (NC), straight through a junction | 0 | 3,613 | -0.304 | -0.598 to -0.028 | no |
| collisions (NC), straight through a junction | 1 | 3,613 | -0.318 | -0.581 to -0.064 | no |
| time-to-collision, straight through a junction | 0 | 3,613 | -0.581 | -0.999 to -0.182 | no |
| time-to-collision, straight through a junction | 1 | 3,613 | -0.692 | -1.077 to -0.354 | no |
| drivable area, light not red | 0 | 540 | -0.926 | -1.837 to -0.180 | no |
| LATERAL: heading error | 0 | 12,102 | +0.0293 deg | +0.0049 to +0.0563 | no |

Moved without a better or worse direction: signed sideways offset at 4 s, seed 0, -0.020 m (A1X-C's own two runs differ by -0.009 m).

Beside it: PDMS 84.155 / 84.240 vs 84.079 / 84.030 (+0.076 / +0.210, not separated; the bar was +1.0). Drivable area +0.313 (not separated) / +0.445 (separated better). Longitudinal: speed and along-track error separated better at seed 1 only. Tactical and strategic: no separated change. Distance keeping (longitudinal): UNAVAILABLE, no lead-agent track on the NAVSIM bridge (n 12,146).
