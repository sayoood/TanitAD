# PREREG_A1_FAN_HEADROOM -- AMENDMENT 1: the checkpoint IDENTIFIER in sec. 2 was wrong; the checkpoint is unchanged

Master Mind, 2026-12-03, sealed by `PREREG_A1_FAN_HEADROOM.AMENDMENT-1.sha256.txt` in the same commit. **No A1 fan has been dumped
and no candidate of any fan has been scored** when this is sealed. The only pod activity under this prereg so far is the
scoring-path PRE-SMOKE (`presmoke/`): 8 tokens whose 149 "candidates" are all A1's own emitted plan, a test of the scorer path and
never a headroom number.

## What changes
Sec. 2 reads: *Checkpoint: A1 `ckpt_ema_12478.pt`, md5 `e3190a46b908fcbbf296f1918240f5d6` (the X2 chosen snapshot).*
The NAME and the intent ("the X2 chosen snapshot") are right; the md5 is the RAW checkpoint `ckpt_12478.pt`'s.
**Corrected: `ckpt_ema_12478.pt`, md5 `0dcb5056cde01233cb43185d52cb0118`.** MEASURED three ways:
* `results/x2_pod/seams/a1_seam_R8_LEGAL{,_s1}.manifest.json`: `"ckpt": ".../ckpt_ema_12478.pt"`, `"ckpt_md5": "0dcb5056..."`
  (the X2 roll's own record);
* `results/selection_pod/sel_chain.log` line 9: `0dcb5056...  .../ckpt_ema_12478.pt` (line 14 is `e3190a46...  .../ckpt_12478.pt`);
* `md5sum` on the pod, 2026-12-03.

## What does not change
Everything else: statistic, thresholds (8.0 / 3.0), controls, tokens, seeds, backend. The runner's constant
`A1_MD5_PREREG` now carries `0dcb5056...` and `tests/test_md5_pin.py` pins it to the X2 seam manifest (mutation: the RAW md5 makes it
FAIL, verified). The sealed prereg body keeps its sha256 `713edb4c...` and is not edited.

## How it was found
`pod_fanhead.sh --dry` on the pod refused: `ZZREFUSE_ckpt_md5 ... != e3190a46...`. The instrument refused rather than rolling;
the same wrong md5 sits in `MODEL_REGISTRY.md` sec. 18 (nt-a1-s0 NAVTEST READ block), corrected in the same commit, logged as
`R-A1-MD5-1` in `RETRACTION_LOG.md`. No X2 number is affected: every X2 roll asserted the md5 read from the pod's own list by NAME.
