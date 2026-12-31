# P5_DESIGN — static obstacles as a separate label category (part 2 plan; NOTHING here is wired)

Evidence: `P5_AUDIT.md`, `p5_class_counts.json`. Module: `stack/tanitad/data/nt_static_remap.py` (`include_static` default False), tests `stack/tests/test_nt_static_remap.py` (9 pass, 5 mutation arms RED as required).

## Which labels change (opt-in only)
| label | today | with the opt-in |
|---|---|---|
| agent join / box3d / VIS-1 rows (`nt_joins.agents_of_frame`, `KIT/nt_joins.py:139`) | 3 classes | + rows with `cls = static_obstacle` |
| FOLLOW / lead (`nt_labels.lead_agents_of_frame`, `KIT/nt_labels.py:92`) | 3 classes | **RECOMMEND: unchanged.** A cone in the forward box would become a "lead" and change FOLLOW/time-gap labels (`BV.lead_for_frame`), a different claim from P5. Keep the lead on the 3-class map. |
| R10-BEV, R10-WPS | already carry statics | unchanged |
| agent-slot class vocabulary (`agent_slots.py:163` = `bev_raster.ALL_CLASSES`, 10 dynamic classes) | no static slot | **DECISION NEEDED**: either add an 11th class `static_obstacle` (head width, `agent_cls_weights_*.json` digests `agent_slots.py:283-320,397`, parity) or train static rows as a separate binary "static-obstacle present" head. Do not map into `protruding_object`. |

## Expected positive-rate change (MEASURED, navtest 12,146 tokens; navtrain sample 4,340 in brackets)
* tokens with >= 1 positive object in the forward 30x10 m box: 74.65 % -> 83.51 % (+8.86 pp, +1,076 tokens, +11.9 % relative) [74.19 -> 87.12 %, +12.9 pp].
* positive OBJECTS in that box: +85 % (39,693 -> 73,617); 70 % of the added objects are `generic_object`, 21 % cones, 8 % barriers, 0.8 % construction signs. Whether `generic_object` is the right thing to call an obstacle is a PI-visible choice: PDM counts it (`STATIC_OBJECT_TYPES`), the audit cannot say what the annotator labels as one.
* tokens where the GT path passes within 1 m of a static: 2 (0.016 %) [0]; within 2 m: 341 (2.8 %) [184, 4.2 %]. So the static positives are almost entirely "beside the path", not "on it". Any claim that P5 will move NC must therefore be tested on the planner side (candidate selection / scorer), not read off label rate.
* PDM: a static hit costs NC 0.5 (agents 0.0), DAC is unaffected directly (`pdm_scorer.py:340,351-358`). The ceiling for an NC gain from statics is half that of agents.

## Trainer hops for part 2 (do NOT build here; other agents own these files)
1. **Join builder**: `nt_joins.agents_of_frame` gets an `include_static` arg (default False) calling `nt_static_remap.class_map`; the join's meta must record it (the label md5 binds the launch). New join file = a NEW artifact, never an overwrite of the banked one (parity: `physicalai-train-e438721ae894`, nothing re-selected).
2. **Trainer flag** in `refc_v3_train.py`: `--nt-static-obstacle` **default OFF**, named in every arm's argv that tests it (a flag whose default disables it must be in the argv or the arm did not test it).
3. **G-DVB**: argv lever == built model's value (class count / static head present). **G-LIVE**: the static loss term finite in the smoke and gradient on the new head / slot > 0, with a zero control (flag OFF must read exactly 0.0) and a mutation: delete the emitting line, require RED. Trace argparse -> namespace -> model attr -> forward -> loss -> backward with file:line (CLAUDE.md, "BUILT, TESTED, AND UNREACHABLE").
4. **Loader twin** (`refcv7_loader.py` and the eval loader): same class map in the eval build (G-EVAL), else train and eval disagree.
5. **Registry pin**: the join md5 + `include_static` + the class count in `MODEL_REGISTRY.md`; a pinned test like `test_physicalai_feature_readset.py` that asserts the static count of the shipped join.
6. **Gate**: `launch_gate.py` per-flag entry (a new flag without a G-DVB entry is refused by the gate itself).

## Admissibility (CLAUDE.md rules)
* Labels derived from GT annotations are offline: privileged signals are fine for labels; inference stays vision-only. The static category must not be fed to the goal path (information-disjoint rule): it is a perception/supervision label, not a goal input.
* Tier: any NAVSIM number from an arm trained on this is T1/T0 per its protocol; this part measures label statistics only (no model number).

## Recommendation
Build part 2 only for the agent join (not the lead), with a separate `static_obstacle` slot class or head, run as ONE arm with a replicate (the paired bootstrap is blind to training variance), and judge it on NC and the 2 m-corridor token subset, not on label rate. Expect a small effect: the label touches ~2.8 % of tokens near the path.
