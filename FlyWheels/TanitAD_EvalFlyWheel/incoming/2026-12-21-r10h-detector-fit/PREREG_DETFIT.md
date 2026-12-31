# PREREG_DETFIT -- R10-H's detection operating point fitted on NAVTRAIN, frozen, read on NAVTEST (MM 4a3d05, 2026-12-21)

PI go, 2026-12-21 ~11:40Z: *"Do 1 and 2 and generate a new high quality video"*. Lever 1 = the display cut-off fitted on training-set
scenes. Written BEFORE any navtrain slot of R10-H is exported; the navtest slots of `PREREG_DETREAD.md` (sha256 6798c779) already exist
and were scored raw (no NMS) there.

## 1. Object and data
* Model: R10-H s0 EMA 21,837 (`ckpt_ema_21837.pt`, md5 20127f16cb766ab6e79fa2be5ceab728), its own `config.json`, inference seed 0.
* FIT set: the H-NT-DECIDE navtrain sample, `/home/nvidia/r8ns/navtrain/NAVTRAIN_SAMPLE_TOKENS.json` (2,089 tokens, 30 logs; NAVTRAIN,
  i.e. inside R10-H's training split -- the registered convention for an operating point is the TRAIN fit, F4B / R8-PERC8-1).
  Export: `r10h_hierx2.py` (hook unchanged) through the sample read's own bridge argv (`sample/r3h_21837/bridge/bridge_wrap_record.json`)
  with a new `--out`. Labels: the same logs' NavSim `anns`, converted as `det_labels.py` (ego frame; vehicle / pedestrian / bicycle).
* READ sets (frozen operating point, never refitted): navtest 1,000 (`det_tokens.json`, DETREAD's export), secondary the 276 reel scenes.
* Scope and matcher: DETREAD's exactly (front 120 deg, 2.5-60 m, |y| <= 16 m; greedy in presence order, one-to-one, nearest unmatched label
  within 2 m; all-point AP).

## 2. The fit rule (F4B / `stack/tanitad/eval/detection_nms.fit_nms`, ported to DETREAD's matcher), per head (box3d, agent)
1. Centre-distance NMS as `detection_nms.centre_nms_keep`: slots with p < P_FLOOR 0.05 always kept; the rest in descending p, a slot is
   dropped iff its BEV centre is within r (inclusive) of an already-kept slot; all classes together.
2. r = the value of R_GRID {0.5, 1, 1.5, 2, 2.5, 3, 4} m with the highest FIT-set AP@2 m; a tie keeps the smaller r.
3. gate = the FIT-set P = R point after that NMS: the presence of the ranked slot minimising |precision - recall| (first such slot).
4. Secondary, never the primary: the FIT-set F1-max gate after the same NMS.
Nothing in 2.1-2.4 reads a navtest slot or label.

## 3. Navtest readouts at the frozen (r, gate), per head
AP@2 m after NMS; paired delta NMS - raw (same scenes); P, R, F1 and conf_ratio = detections / labels at the gate; boxes per detected
object at the gate (labels with >= 1 slot >= gate within 2 m: mean count), raw vs NMS; C1 shuffle (DETREAD's derangement) at the same
point. Interval: log-cluster bootstrap over the navtest logs, 2,000 draws, seed 20261221 -- it answers *another draw of LOGS*, never
another training run or another inference seed (one model, one inference seed).

## 4. Decision rule (box3d head primary; the agent head read by the same rule, secondary)
The fitted point is ADMITTED as the display operating point iff ALL of:
* (a) delta AP@2 m (NMS - raw) > 0 with its 95 % CI above 0;
* (b) boxes per detected object after NMS <= 1.20;
* (c) conf_ratio at the frozen gate in [0.5, 1.5] (the registered A10 band);
* (d) C1 shuffle AP at the frozen point < 0.5 x the main AP.
If only (c) fails, the display uses the secondary F1-max gate (2.4) and says so. If (a), (b) or (d) fails, the point is NOT admitted;
the video keeps DETREAD's raw display and the failure is reported with the next lever.

## 5. What this is not
* No training. The planner does NOT read NMS'd or re-gated presence (`detection_nms.py` design rule): no driving output changes, so the
  four driving families are NOT APPLICABLE here (no planner input moves); tier = T0 perception, label level.
* Not a claim that better detection improves driving: D-EP2B-SCALE-1 (2026-12-06, A1, navtest) measured a perfect agent list at A1's own
  presence scale at +0.08 [-0.13, +0.29] PDMS through the same wiring.
