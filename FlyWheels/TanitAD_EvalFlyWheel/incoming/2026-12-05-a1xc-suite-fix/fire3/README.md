# A1X-C fire 3: launched, R3 passed (2026-12-05, MM 4a3d05)

* `a1x_fire_resume.out`: the driver `a1x_fire_resume_bde8.sh`. It refuses unless the R2 blob is ea7a2919 and the R3 blob is f11970a6. FIRE OK at 07:09:32Z; R3_PASS at 07:17:32Z.
* `a1x_fire3.out`: `a1x_prelaunch.sh fire` printed `ZZNTFIRE-OKZZ`. The yield marker `NT_LAUNCH_PENDING`, which fire leaves for the MM, was deleted at 07:20:57Z after R3 passed.
* `a1x_r3.json` / `a1x_r3.out`: R3_PASS at first logged step 12,500. Factor 0.531387 against the schedule's 0.531322.
* `PASS_bde8fb192c0c.json` (md5 b5462aac7866a829d944751a4d8d6a02) and `gate_verify_1.json`: the token and the supervisor's verify, verdict MATCH.
* `sup_nt-a1x-cont-s0.log`: the supervisor log. `train_head95.log`: the first 95 lines of `train.log`, through the first eval and its two Watch alarms.
* The Watch alarms (box3d conf_ratio 0.0177, agent 0.0) also appear 25 times each in A1's own `train.log`, so they are not new to A1X-C.
