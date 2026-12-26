# `_w_*` parity census: trainer vs eval loader (MM 2026-12-08)

**What it pins.** launch_gate G-EVAL (`eval_identity`, the `model attribute` loop) compares every `_w_*` attribute of the
trainer-captured model with the eval loader's build. At 1fd86c8c it refused R10-SCR on
`model attribute _w_r10: trainer 1.0 vs loader '<absent>'`, found only at the gate (~1 h of Thor plus a full re-cycle after the bind).
`stack/tests/test_r10scr_loader_weight.py` pins that one name. `stack/tests/test_w_attr_parity.py` pins the class: the set of
`_w_*` names the trainer sets on `model` must equal the set the loader sets, so a new weight set by the trainer alone goes RED in the
suite, before any bind.

## Evidence (MEASURED on the dev box, CPU, Python -I, minimal trees exported with `core.autocrlf=false`)

| file | what |
|---|---|
| `mutate_check.py` | file-level mutation check: census of both files, test (a) on the tip, then on the loader with its `_w_r10` line replaced by `pass` and on the trainer with a new `model._w_new_term = 1.0`; files restored and md5-checked after each arm |
| `mutate_check_91c91255.json` | its output at tip 91c91255: 12 == 12 names, identical sets; baseline rc 0; both mutants rc 1 (FAILED); both files restored byte-identical; `ok: true` |
| `history_1fd86c8c.txt` | the new test run on the trainer and loader **as they were at 1fd86c8c** (the commit G-EVAL refused): test (a) FAILS with `{'trainer_only': ['_w_r10'], 'loader_only': []}`, the same name G-EVAL refused on |

At the tip the new file reads 6 passed, alongside the existing `test_r10scr_loader_weight.py` a and c (8 passed in total).
At 1fd86c8c, tests b, d1 and d2 also fail. That is expected: they assume the fixed loader (b needs `_w_r10` in the loader census,
and the d-arms take the fixed loader as their base).

## Scope and limits

* The census reads literal names only: `model._w_x = ...` (also tuple, annotated and augmented targets) and `setattr(model, "_w_x", ...)`.
  A name built at run time (`setattr(model, f"_w_{k}", ...)`) is invisible to it. G-EVAL on the real smoke stays the authoritative check;
  this is the early warning that runs in the suite.
* The weights set through shared attach modules (`_w_r10_bev_sem` via `refcv10_bevsem.WEIGHT_ATTR`, `_w_r10_wps`) are covered by
  test (c): the trainer and the loader both call `_r10b.attach(model, args)` and `_r10w.attach(model, args)`.
* The post-capture dose re-sets (`_w_map_hires`, `_w_r10_bev_sem`, `_w_traj`) happen after `_dvb.refuse_on_mismatch(... where="train")`.
  The captured model does not carry the shared-module ones, and `_w_map_hires` is in both censuses already.
* For R10-WPS this confirms by test what the MM's 09:20Z source read concluded: R10-WPS cannot hit the 1fd86c8c `_w_` refusal class.
