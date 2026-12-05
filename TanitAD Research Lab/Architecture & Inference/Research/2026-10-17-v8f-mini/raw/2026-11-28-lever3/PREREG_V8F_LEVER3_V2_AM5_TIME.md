# Amendment 5: the time of the freeze

The header of `PREREG_V8F_LEVER3_V2_AM5.md` (sha256 dc85ea58...) says "Frozen 2026-11-30 07:40Z". That time is wrong: the MM wrote it by estimate, ahead of the clock. The freeze is the landing commit `c654d73d`, committed **2026-11-30T07:00:26Z** (git commit date 08:00:26+01:00). The amendment file is left as landed, so its sha256 still matches.

At 07:00:26Z no rollout of D3K or D9K existed and no read of them had run: the read driver was stopped before 07:00Z having run no step (no `read/READ_SEQ.json` existed), was relaunched at 07:01Z, and waits for free memory before its first step.
