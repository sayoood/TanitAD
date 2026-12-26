"""patch_trainer180.py SRC DST -- card ADD180 (draft): add the LEVEL-1 probe form of the ACTCONS-RH term under a new flag `--act-cons-level {1, 2}` (default 2) to a COPY of the ADD157 trainer.

Input: the ADD157 trainer 72d85ede (= actcons_rh/tools/patch_trainer.py applied to the RH trainer f97f0b43; tree_a157's trainer). Every anchor must match exactly once.
Default 2 = the ADD157 trainer bit for bit: every level-2 call goes through tanitad.models.act_cons_lvl, which delegates level 2 to act_cons_rh unchanged; with --w-act-cons 0 the loop runs
no new line. The flag has a FLAG_CHECKS entry (kind data:act_cons) and is read back from the BUILT record info["act_cons"]["level"] by bad_act_cons (G-DVB); with --w-act-cons 0 a non-default
level is refused (declared, builds nothing)."""
import hashlib
import sys

src, dst = sys.argv[1], sys.argv[2]
s = open(src, encoding="utf-8", newline="").read()
assert hashlib.sha256(s.encode("utf-8")).hexdigest().startswith("72d85ede"), "input is not the ADD157 trainer 72d85ede"


def rep(old, new, count=1):
    global s
    n = s.count(old)
    assert n == count, (n, old[:120])
    s = s.replace(old, new)


# 1. import
rep("from tanitad.models import act_cons_rh as ACR  # noqa: E402",
    "from tanitad.models import act_cons_lvl as ACLV  # noqa: E402     PREREG_V8F_PROOF_ADD180: --act-cons-level dispatch (level 2 delegates to act_cons_rh unchanged; level 1 = the level-1 probe form)\n"
    "from tanitad.models import act_cons_rh as ACR  # noqa: E402")

# 2. FLAG_CHECKS entry
rep('    "w_act_cons": "data:act_cons", "act_cons_probe": "data:act_cons", "act_cons_probe_sha256": "data:act_cons", "act_cons_max": "data:act_cons",\n',
    '    "w_act_cons": "data:act_cons", "act_cons_probe": "data:act_cons", "act_cons_probe_sha256": "data:act_cons", "act_cons_max": "data:act_cons",\n'
    '    # PREREG_V8F_PROOF_ADD180: --act-cons-level read back from the BUILT record info["act_cons"]["level"] (ACLV.build_record) by bad_act_cons -> ACLV.check_record; W 0 + a non-default level = refused\n'
    '    "act_cons_level": "data:act_cons",\n')

# 3. the flag (after --act-cons-max)
rep('    ap.add_argument("--launch-intent-w", dest="launch_intent_w", type=float, default=0.0,\n',
    '    ap.add_argument("--act-cons-level", dest="act_cons_level", type=int, choices=ACLV.LEVELS, default=ACLV.LEVEL_DEFAULT,\n'
    '                    help="ACTCONS (PREREG_V8F_PROOF_ADD180): 2 (default) = the ADD157 level-2 term, bit for bit; 1 = the LEVEL-1 probe form: the level-1 predictor rolled 10 steps (2.0 s) from the DETACHED level-1 state "\n'
    '                         "of frame s under the logged / offset level-1 actions, read at steps 6 and 10 (T 1.2 / 2.0 s) by a FROZEN level-1 probe (meta.level 1); gradient reaches the level-1 predictor and the "\n'
    '                         "action embedding only. A value other than the default needs --w-act-cons > 0")\n'
    '    ap.add_argument("--launch-intent-w", dest="launch_intent_w", type=float, default=0.0,\n')

# 4. bad_act_cons: W 0 clause, buildable, record check
rep('        if a.act_cons_max != ACR.ACT_CONS_MAX_DEFAULT:\n'
    '            bad.append(f"act_cons_max {a.act_cons_max} declared with --w-act-cons 0: a lever that is declared and does nothing")\n',
    '        if a.act_cons_max != ACR.ACT_CONS_MAX_DEFAULT:\n'
    '            bad.append(f"act_cons_max {a.act_cons_max} declared with --w-act-cons 0: a lever that is declared and does nothing")\n'
    '        if getattr(a, "act_cons_level", ACLV.LEVEL_DEFAULT) != ACLV.LEVEL_DEFAULT:\n'
    '            bad.append(f"act_cons_level {a.act_cons_level} declared with --w-act-cons 0: a lever that is declared and does nothing")\n')
rep("    bad += ACR.check_buildable(cfg, model)\n",
    "    bad += ACLV.check_buildable(cfg, model, getattr(a, \"act_cons_level\", ACLV.LEVEL_DEFAULT))                                     # PREREG_V8F_PROOF_ADD180: level 2 = ACR.check_buildable\n")
rep('    if rec.get("starts") != ACR.valid_starts(cfg.hmax) or not rec.get("starts") or rec.get("l2_k") != ACR.L2_K or rec.get("level") != 2:\n'
    '        bad.append(f"act_cons: built level {rec.get(\'level\')} k {rec.get(\'l2_k\')} from starts {rec.get(\'starts\')}, expected level 2 k {ACR.L2_K} from {ACR.valid_starts(cfg.hmax)}")\n',
    '    bad += ACLV.check_record(rec, cfg, getattr(a, \"act_cons_level\", ACLV.LEVEL_DEFAULT))                                         # PREREG_V8F_PROOF_ADD180: declared level vs the BUILT record (level 2: the ADD157 condition verbatim)\n')

# 5. G-LIVE probe: reach set and the two term calls and the apply call by level
rep('    reach = {"predictor_L2": [p for p in st.predictors[1].parameters()], "macro_L2": [p for p in st.macro_encoders[0].parameters()], "act_embed": [p for p in st.act_embed.parameters()]}\n',
    '    reach = ACLV.reach_groups(m, a.act_cons_level)                                                # PREREG_V8F_PROOF_ADD180: level 2 = the ADD157 set; level 1 = predictor_L1 + act_embed\n')
rep('        r = ACR.act_cons_term(m, out["adapt"], bb, d, a.act_cons_max, probe_ac)\n',
    '        r = ACLV.act_cons_term(m, out["adapt"], bb, d, a.act_cons_max, probe_ac, a.act_cons_level)\n')
rep('    r1 = ACR.apply_act_cons(TT, m, out, bt, a.w_act_cons, d, a.act_cons_max, probe_ac)             # the loop\'s own call\n',
    '    if a.act_cons_level == ACLV.LEVEL_DEFAULT:                                                     # PREREG_V8F_PROOF_ADD180: level 2 = the ADD157 line, unchanged\n'
    '        r1 = ACR.apply_act_cons(TT, m, out, bt, a.w_act_cons, d, a.act_cons_max, probe_ac)             # the loop\'s own call\n'
    '    else:\n'
    '        r1 = ACLV.apply_act_cons(TT, m, out, bt, a.w_act_cons, d, a.act_cons_max, probe_ac, a.act_cons_level)   # the loop\'s own level-1 call\n')
rep('    rc = ACR.act_cons_term(m, m.loss(dict(ctl), p_gt=0.5, gen=torch.Generator().manual_seed(11))["adapt"], ctl, d, a.act_cons_max, probe_ac)\n',
    '    rc = ACLV.act_cons_term(m, m.loss(dict(ctl), p_gt=0.5, gen=torch.Generator().manual_seed(11))["adapt"], ctl, d, a.act_cons_max, probe_ac, a.act_cons_level)\n')
rep('        raise AssertionError(f"act cons probe: the term does not reach the level-2 predictor / macro encoder / action embedding: {rec}")\n',
    '        raise AssertionError(f"act cons probe: the term does not reach its declared parameter groups {sorted(reach)} (level {a.act_cons_level}): {rec}")\n')

# 6. main: buildable + probe level, the BUILT record by level
rep("        why = ACR.check_buildable(cfg, model)\n",
    "        why = ACLV.check_buildable(cfg, model, a.act_cons_level) + ACLV.check_probe_level(probe_ac, a.act_cons_level)   # PREREG_V8F_PROOF_ADD180: a probe of another level reads nothing\n")
rep("            info[\"act_cons\"] = ACR.build_record(a.w_act_cons, a.act_cons_max, cfg, model, probe_ac)\n",
    "            info[\"act_cons\"] = ACLV.build_record(a.w_act_cons, a.act_cons_max, cfg, model, probe_ac, a.act_cons_level)   # level 2 = ACR.build_record\n")

# 7. levers / summary: the level, on level-1 arms only (a level-2 record keeps the ADD157 key set)
rep('            levers[k_] = info["act_cons"][k_]\n',
    '            levers[k_] = info["act_cons"][k_]\n'
    '        if info["act_cons"]["level"] != ACLV.LEVEL_DEFAULT:                # PREREG_V8F_PROOF_ADD180: level-1 arms only (read from the BUILT record)\n'
    '            levers["act_cons_level"] = info["act_cons"]["level"]\n')
rep('        summary["act_cons_n_valid"], summary["act_cons_term_mean"] = ac_tot["n_valid"], ac_tot["term_sum"] / max(ac_tot["steps"], 1)\n',
    '        summary["act_cons_n_valid"], summary["act_cons_term_mean"] = ac_tot["n_valid"], ac_tot["term_sum"] / max(ac_tot["steps"], 1)\n'
    '        if a.act_cons_level != ACLV.LEVEL_DEFAULT:                         # PREREG_V8F_PROOF_ADD180: level-1 arms only\n'
    '            summary["act_cons_level"] = a.act_cons_level\n')

# 8. the loop: a level-1 block BEFORE the ADD157 block; the ADD157 block's body lines stay byte for byte (only its header gains the level condition)
rep("                if ac_on:                                              # PREREG_V8F_PROOF_ADD157: ONE call adds W x term to the total (ACR.apply_act_cons; offsets from a dedicated generator)\n",
    "                if ac_on and a.act_cons_level != ACLV.LEVEL_DEFAULT:   # PREREG_V8F_PROOF_ADD180: the LEVEL-1 form; ONE call adds W x term to the total (ACLV.apply_act_cons; the same offset generator)\n"
    "                    d_ac = ACR.draw_offsets(a.seed, step, int(b[\"frame_ok\"].shape[0]), a.act_cons_max)\n"
    "                    ACLV.apply_act_cons(T, model, out, b, a.w_act_cons, d_ac, a.act_cons_max, probe_ac, a.act_cons_level)   # <- the loop's level-1 call (a mutation deletes it: the guard below goes RED)\n"
    "                    if \"act_cons\" not in T:\n"
    "                        raise SystemExit(f\"ZZACT-CONS-NOT-APPLIEDZZ step {step}: --w-act-cons {a.w_act_cons} --act-cons-level {a.act_cons_level} but the loop did not apply the term (no act_cons key in the step's terms)\")\n"
    "                    ac_tot[\"n_valid\"] += float(T[\"act_cons_n\"])\n"
    "                    ac_tot[\"term_sum\"] += float(T[\"act_cons\"])\n"
    "                    ac_tot[\"steps\"] += 1\n"
    "                if ac_on and a.act_cons_level == ACLV.LEVEL_DEFAULT:   # PREREG_V8F_PROOF_ADD157 (level 2, body unchanged): ONE call adds W x term to the total (ACR.apply_act_cons; offsets from a dedicated generator)\n")
open(dst, "w", encoding="utf-8", newline="").write(s)
print("stage-2 written", hashlib.sha256(s.encode()).hexdigest())
