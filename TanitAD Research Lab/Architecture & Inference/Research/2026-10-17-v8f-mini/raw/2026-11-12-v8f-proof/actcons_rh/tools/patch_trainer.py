"""patch_trainer.py SRC DST -- card ADD157: port ACTCONS-RH onto a COPY of the RH trainer (f97f0b43). Every anchor must match exactly once."""
import hashlib
import sys

src, dst = sys.argv[1], sys.argv[2]
s = open(src, encoding="utf-8", newline="").read()
assert hashlib.sha256(s.encode("utf-8")).hexdigest().startswith("f97f0b43"), "base trainer is not f97f0b43"


def rep(old, new, count=1):
    global s
    n = s.count(old)
    assert n == count, (n, old[:120])
    s = s.replace(old, new)


# 1. import
rep("from tanitad.models import v8f_mini as M  # noqa: E402\n",
    "from tanitad.models import v8f_mini as M  # noqa: E402\n"
    "from tanitad.models import act_cons_rh as ACR  # noqa: E402      PREREG_V8F_PROOF_ADD157 ACTCONS-RH: the action-consistency term read through a FROZEN L2 gap probe (training only; no module, no key, no cfg field)\n")

# 2. FLAG_CHECKS entries (one kind, read back from the BUILT record info["act_cons"] by bad_act_cons)
rep('    "t_stok_dir": "data:stok", "t_stok_shuffle": "data:stok", "freeze": "lever:frozen", "v10_md5": "data:v10_md5",\n}\n',
    '    "t_stok_dir": "data:stok", "t_stok_shuffle": "data:stok", "freeze": "lever:frozen", "v10_md5": "data:v10_md5",\n'
    '    # PREREG_V8F_PROOF_ADD157 (ACTCONS-RH): `data:act_cons` = read back from the BUILT record info["act_cons"] (ACR.build_record: the LOADED probe file, its sha256, width and base checkpoint, the start set, the reads)\n'
    '    # argv -> ACR.load_probe (sha256 + width + base sha == the init checkpoint\'s) -> info["act_cons"] -> declared_vs_built (bad_act_cons) -> act_cons_probe (G-LIVE: gradient reach, exact zeros, all-invalid control,\n'
    '    # total(W) - total(0) == W x term) -> ACR.apply_act_cons in the loop (ONE line; a deleted line raises ZZACT-CONS-NOT-APPLIEDZZ)\n'
    '    "w_act_cons": "data:act_cons", "act_cons_probe": "data:act_cons", "act_cons_probe_sha256": "data:act_cons", "act_cons_max": "data:act_cons",\n}\n')

# 3. flags (after --w-acc)
rep('    ap.add_argument("--launch-intent-w", dest="launch_intent_w", type=float, default=0.0,\n',
    '    ap.add_argument("--w-act-cons", dest="w_act_cons", type=float, default=0.0,\n'
    '                    help="ACTCONS-RH (PREREG_V8F_PROOF_ADD157): W > 0 adds W x term to the loss. term = mean over the valid (sample, start frame s in 0, 2, 4) pairs and T = 1.2 s / 2.0 s of | g(offset rollout) - g(logged rollout) + 0.5 d T^2 | [m]: "\n'
    '                         "the LEVEL-2 predictor is rolled 5 steps (context 1) from the DETACHED level-2 state of frame s under the macro actions of the logged level-1 actions (no gradient) and of the same actions + one offset "\n'
    '                         "d ~ U(-max, +max) m/s2 per sample on the acceleration channel (gradient); g = the FROZEN linear gap probe of --act-cons-probe. Valid: a label lead at frame s (0 to 60 m), a real frame, ego speed >= 2 x max. "\n'
    '                         "Refused with --dagger-p / --ego-perturb-p / --recover-p / --t2-bank-p > 0 (they rewrite the logged actions). Training only. Default 0.0 = the RH trainer, bit for bit")\n'
    '    ap.add_argument("--act-cons-probe", dest="act_cons_probe", default=None,\n'
    '                    help="ACTCONS-RH: the frozen L2 gap probe file (ACR.save_probe: w [wm_dim], b, meta.base_sha256 = the init checkpoint\'s sha256). Required with --w-act-cons > 0, refused without it")\n'
    '    ap.add_argument("--act-cons-probe-sha256", dest="act_cons_probe_sha256", default=None,\n'
    '                    help="ACTCONS-RH: the declared sha256 of --act-cons-probe; the LOADED file must hash to it")\n'
    '    ap.add_argument("--act-cons-max", dest="act_cons_max", type=float, default=ACR.ACT_CONS_MAX_DEFAULT,\n'
    '                    help="ACTCONS-RH: the half-width of the offset range [m/s2] and (x 2.0 s) the speed bound of a valid start. Default 1.5. A value other than the default needs --w-act-cons > 0")\n'
    '    ap.add_argument("--launch-intent-w", dest="launch_intent_w", type=float, default=0.0,\n')

# 4. bad_act_cons + call
rep("def declared_vs_built(a, cfg, model, opt, data_info, enc=None, ego=None, sched=None, dag=None, comp=None, rec=None, t2b=None) -> list:\n",
    'def bad_act_cons(a, cfg, model, data_info) -> list:\n'
    '    """PREREG_V8F_PROOF_ADD157 (G-DVB): the four ACTCONS-RH flags read back from the BUILT record ``info["act_cons"]`` (ACR.build_record, written only after ACR.load_probe accepted the file).\n'
    '    W = 0 (off): no record may exist, and --act-cons-probe / --act-cons-probe-sha256 must be absent and --act-cons-max the default (declared, builds nothing = refused).\n'
    '    W > 0: the record equals every declared value (weight, max, the probe path AND the sha256 the loader hashed), the model can run the term, and the stages that rewrite the logged actions are off."""\n'
    '    rec = (data_info or {}).get("act_cons")\n'
    '    bad = []\n'
    '    if not (math.isfinite(a.w_act_cons) and a.w_act_cons >= 0.0):\n'
    '        bad.append(f"w_act_cons {a.w_act_cons!r} must be a finite number >= 0")\n'
    '    if not (math.isfinite(a.act_cons_max) and a.act_cons_max > 0.0):\n'
    '        bad.append(f"act_cons_max {a.act_cons_max!r} must be a finite number > 0")\n'
    '    if a.w_act_cons == 0.0:\n'
    '        if rec:\n'
    '            bad.append("w_act_cons 0 declared but an act-cons stage was built")\n'
    '        if a.act_cons_probe or a.act_cons_probe_sha256:\n'
    '            bad.append("--act-cons-probe / --act-cons-probe-sha256 declared with --w-act-cons 0: a lever that is declared and does nothing")\n'
    '        if a.act_cons_max != ACR.ACT_CONS_MAX_DEFAULT:\n'
    '            bad.append(f"act_cons_max {a.act_cons_max} declared with --w-act-cons 0: a lever that is declared and does nothing")\n'
    '        return bad\n'
    '    bad += ACR.check_buildable(cfg, model)\n'
    '    if not a.act_cons_probe:\n'
    '        bad.append("w_act_cons > 0 declared without --act-cons-probe: the term has no gap read")\n'
    '    if not rec:\n'
    '        return bad + [f"w_act_cons > 0 declared but no act-cons stage was built ({(data_info or {}).get(\'act_cons_refused\')})"]\n'
    '    for k in ("w_act_cons", "act_cons_max", "act_cons_probe", "act_cons_probe_sha256"):\n'
    '        if rec.get(k) != getattr(a, k):\n'
    '            bad.append(f"{k}: declared {getattr(a, k)!r} but built {rec.get(k)!r}")\n'
    '    if rec.get("starts") != ACR.valid_starts(cfg.hmax) or not rec.get("starts") or rec.get("l2_k") != ACR.L2_K or rec.get("level") != 2:\n'
    '        bad.append(f"act_cons: built level {rec.get(\'level\')} k {rec.get(\'l2_k\')} from starts {rec.get(\'starts\')}, expected level 2 k {ACR.L2_K} from {ACR.valid_starts(cfg.hmax)}")\n'
    '    if rec.get("probe_width") != int(cfg.wm_dim):\n'
    '        bad.append(f"act_cons: probe width {rec.get(\'probe_width\')} != wm_dim {cfg.wm_dim}")\n'
    '    want_base = ((data_info or {}).get("init_ckpt") or {}).get("sha256")\n'
    '    if rec.get("probe_base_sha256") != want_base:\n'
    '        bad.append(f"act_cons: the probe was fitted on base {rec.get(\'probe_base_sha256\')}, the run starts from {want_base}")\n'
    '    if not rec.get("start_state_detached") or rec.get("probe_is_parameter"):\n'
    '        bad.append("act_cons: the start state must be detached and the probe must not be a parameter")\n'
    '    for flag in ("ego_perturb_p", "dagger_p", "recover_p", "t2_bank_p"):\n'
    '        val = getattr(a, flag, 0.0) or 0.0\n'
    '        if val != 0.0:\n'
    '            bad.append(f"w_act_cons > 0 with --{flag.replace(\'_\', \'-\')} {val}: the term reads the LOGGED actions, which that stage rewrites")\n'
    '    if a.encoder != "cache" or a.wm_only or a.wm_windows == "wmonly":\n'
    '        bad.append("w_act_cons is built for the cached-token full loss only (not --encoder lora, --wm-only or --wm-windows wmonly)")\n'
    '    return bad\n'
    '\n\n'
    "def declared_vs_built(a, cfg, model, opt, data_info, enc=None, ego=None, sched=None, dag=None, comp=None, rec=None, t2b=None) -> list:\n")
rep("    bad += bad_ego_dagger(a, comp, ego, dag)                                                     # AMEND1 section 1: --ego-perturb-with-dagger read back from the BUILT stage\n",
    "    bad += bad_ego_dagger(a, comp, ego, dag)                                                     # AMEND1 section 1: --ego-perturb-with-dagger read back from the BUILT stage\n"
    "    bad += bad_act_cons(a, cfg, model, data_info)                                                # PREREG_V8F_PROOF_ADD157: the four ACTCONS-RH flags read back from the BUILT record (the LOADED probe) and the refused combinations\n")

# 5. the G-LIVE probe + the label stage (before main)
rep("def main(argv=None):\n",
    'def act_cons_stage(batch: dict, ACL: dict):\n'
    '    """PREREG_V8F_PROOF_ADD157: ``ac_gap`` [B, F] of the window frames (the join\'s row-aligned lead gap; NaN = no lead / no label), looked up by the sample\'s clip index and cache step. Called BEFORE any ego stage."""\n'
    '    return ACR.window_lead_gap(batch, ACL["gap"], ACL["off"], ACL["n"])\n'
    '\n\n'
    'def act_cons_probe(model, batch, cfg, a, probe_ac) -> dict:\n'
    '    """G-LIVE for ACTCONS-RH on a COPY of the model on the CPU and the real probe batch, through the SAME call the loop makes (ACR.apply_act_cons). Requires (AssertionError otherwise):\n'
    '      term          finite with > 0 valid (sample, start) pairs\n'
    '      contribution  total(W) - total(0) == W x term (rtol 1e-4): DELETE the total line and this reads 0.0 (and apply_act_cons raises) -> RED\n'
    '      reach         gradient of the term > 0 on the level-2 predictor, the level-2 macro encoder and the action embedding\n'
    '      zeros         the gradient of the term on EVERY other parameter is EXACTLY 0.0\n'
    '      control       an all-invalid batch (no lead label) gives term exactly 0.0 with no graph; W 0: the block is never entered"""\n'
    '    if a.w_act_cons <= 0.0:\n'
    '        return {"act_cons": "off", "pass": True}\n'
    '    m = copy.deepcopy(model).cpu()\n'
    '    m.train()\n'
    '    bt = {k: (v.cpu() if torch.is_tensor(v) else v) for k, v in batch.items()}\n'
    '    d = ACR.draw_offsets(a.seed, 0, int(bt["frame_ok"].shape[0]), a.act_cons_max)\n'
    '    st = m.wm.stack\n'
    '    reach = {"predictor_L2": [p for p in st.predictors[1].parameters()], "macro_L2": [p for p in st.macro_encoders[0].parameters()], "act_embed": [p for p in st.act_embed.parameters()]}\n'
    '    ids = {id(p) for ps in reach.values() for p in ps}\n'
    '    g = lambda ps: float(sum((p.grad.abs().sum() for p in ps if p.grad is not None), torch.zeros(())))   # noqa: E731\n'
    '\n'
    '    def term_grads(bb):\n'
    '        m.zero_grad(set_to_none=True)\n'
    '        out = m.loss(dict(bb), p_gt=0.5, gen=torch.Generator().manual_seed(11))\n'
    '        r = ACR.act_cons_term(m, out["adapt"], bb, d, a.act_cons_max, probe_ac)\n'
    '        if r["term"].requires_grad:\n'
    '            r["term"].backward()\n'
    '        return r\n'
    '\n'
    '    r = term_grads(bt)\n'
    '    rec = {"act_cons": "on", "w_act_cons": a.w_act_cons, "act_cons_max": a.act_cons_max, "probe_sha256": probe_ac["sha256"], "term": float(r["term"].detach()), "n_valid": float(r["n_valid"]),\n'
    '           "n_rows": float(r["n_rows"]), "n_batch": int(bt["frame_ok"].shape[0]), "starts": ACR.valid_starts(cfg.hmax)}\n'
    '    for k, ps in reach.items():\n'
    '        rec[f"grad_norm_{k}"] = g(ps)\n'
    '    rec["grad_abs_sum_elsewhere"] = g([p for p in m.parameters() if id(p) not in ids])\n'
    '    m.zero_grad(set_to_none=True)\n'
    '    out = m.loss(dict(bt), p_gt=0.5, gen=torch.Generator().manual_seed(11))\n'
    '    TT = {"total": out["terms"]["total"]}\n'
    '    tot0 = float(TT["total"].detach())                                                            # total(0) of the SAME forward\n'
    '    r1 = ACR.apply_act_cons(TT, m, out, bt, a.w_act_cons, d, a.act_cons_max, probe_ac)             # the loop\'s own call\n'
    '    rec["total_diff"] = float(TT["total"].detach()) - tot0\n'
    '    rec["w_x_term"] = a.w_act_cons * float(r1["term"].detach())\n'
    '    ctl = dict(bt)\n'
    '    ctl["ac_gap"] = torch.full_like(bt["ac_gap"], float("nan"))                                   # no label lead anywhere\n'
    '    m.zero_grad(set_to_none=True)\n'
    '    rc = ACR.act_cons_term(m, m.loss(dict(ctl), p_gt=0.5, gen=torch.Generator().manual_seed(11))["adapt"], ctl, d, a.act_cons_max, probe_ac)\n'
    '    rec["control_all_invalid_term"], rec["control_all_invalid_has_graph"] = float(rc["term"]), bool(rc["term"].requires_grad)\n'
    '    if not (rec["n_valid"] > 0.0 and math.isfinite(rec["term"])):\n'
    '        raise AssertionError(f"act cons probe: no valid (sample, start) pair on the probe batch or the term is not finite: {rec}")\n'
    '    if not all(rec[f"grad_norm_{k}"] > 0.0 for k in reach):\n'
    '        raise AssertionError(f"act cons probe: the term does not reach the level-2 predictor / macro encoder / action embedding: {rec}")\n'
    '    if rec["grad_abs_sum_elsewhere"] != 0.0:\n'
    '        raise AssertionError(f"act cons probe: the term reaches a parameter outside the level-2 predictor / macro encoder / action embedding (must be exactly 0.0): {rec}")\n'
    '    if not math.isclose(rec["total_diff"], rec["w_x_term"], rel_tol=1e-4, abs_tol=1e-6 * max(1.0, abs(tot0))) or (rec["w_x_term"] != 0.0 and rec["total_diff"] == 0.0):\n'
    '        raise AssertionError(f"act cons probe: total(W) - total(0) != W x term (a deleted or detached total line): {rec}")\n'
    '    if rec["control_all_invalid_term"] != 0.0 or rec["control_all_invalid_has_graph"]:\n'
    '        raise AssertionError(f"act cons probe: the all-invalid control does not read exactly 0.0 without a graph: {rec}")\n'
    '    rec["pass"] = True\n'
    '    return rec\n'
    '\n\n'
    "def main(argv=None):\n")
# 6. main: load the probe (after the init checkpoint: its sha256 is the probe's base), the BUILT record, the label arrays
rep("    if a.freeze and not a.wm_only:\n        freeze_groups(model, a.freeze)",
    "    probe_ac, ACL = None, None                                       # PREREG_V8F_PROOF_ADD157 ACTCONS-RH: off by default (no file read, nothing built)\n"
    "    if a.w_act_cons > 0.0 and a.act_cons_probe:\n"
    "        try:\n"
    "            probe_ac = ACR.load_probe(a.act_cons_probe, a.act_cons_probe_sha256, int(cfg.wm_dim), (info.get(\"init_ckpt\") or {}).get(\"sha256\"))\n"
    "        except (ValueError, OSError) as e:\n"
    "            raise SystemExit(f\"ZZDVB-REFUSEDZZ act-cons-probe {a.act_cons_probe}: {e}\")\n"
    "        why = ACR.check_buildable(cfg, model)\n"
    "        if why:\n"
    "            info[\"act_cons_refused\"] = why                           # no record: bad_act_cons refuses with the reasons\n"
    "        else:\n"
    "            info[\"act_cons\"] = ACR.build_record(a.w_act_cons, a.act_cons_max, cfg, model, probe_ac)\n"
    "            gap = np.full(len(J[\"lead_gap\"]), 20.0, np.float32) if a.synthetic else np.asarray(J[\"lead_gap\"], np.float32)   # synthetic: a PLANTED 20 m lead (its join has none); real: the join's row-aligned gap\n"
    "            ACL = {\"gap\": gap, \"off\": np.asarray(J[\"off\"]), \"n\": np.asarray(J[\"n\"])}\n"
    "            info[\"act_cons\"][\"labels\"] = \"synthetic-planted-20m\" if a.synthetic else \"join lead_gap (finite rows)\"\n"
    "            info[\"act_cons\"][\"n_label_rows\"] = int(np.isfinite(gap).sum())\n"
    "    if a.freeze and not a.wm_only:\n        freeze_groups(model, a.freeze)")
# 7. probe batch label
rep('            probe["lead_y"], probe["lead_has"], probe["lead_near"] = lead_stage(probe, LL)\n',
    '            probe["lead_y"], probe["lead_has"], probe["lead_near"] = lead_stage(probe, LL)\n'
    '        if ACL is not None:                              # PREREG_V8F_PROOF_ADD157: the window lead gaps of the probe batch (the loop\'s own stage)\n'
    '            probe["ac_gap"] = act_cons_stage(probe, ACL)\n')
# 8. the G-LIVE probe call, levers and selfcheck keys
rep('            raise SystemExit(f"ZZDVB-REFUSEDZZ lead-head: {e}")\n    levers = model.built_levers()\n',
    '            raise SystemExit(f"ZZDVB-REFUSEDZZ lead-head: {e}")\n'
    '    try:\n'
    '        acp = act_cons_probe(model, probe, cfg, a, probe_ac) if (a.w_act_cons > 0.0 and enc is None) else {"act_cons": "off", "pass": True}   # PREREG_V8F_PROOF_ADD157: G-LIVE; off: nothing runs\n'
    '    except (AssertionError, ValueError, RuntimeError) as e:\n'
    '        raise SystemExit(f"ZZDVB-REFUSEDZZ act-cons: {e}")\n'
    '    model.to(dev).train()\n'
    '    levers = model.built_levers()\n')
rep('    levers["init_ckpt"] = info.get("init_ckpt")\n',
    '    levers["init_ckpt"] = info.get("init_ckpt")\n'
    '    if a.w_act_cons > 0.0:                                             # PREREG_V8F_PROOF_ADD157: lever-ON arms only (a flag-off selfcheck.json keeps its key set); read from the BUILT record\n'
    '        for k_ in ("w_act_cons", "act_cons_max", "act_cons_probe_sha256", "probe_base_sha256"):\n'
    '            levers[k_] = info["act_cons"][k_]\n')
rep('    if ident is not None:\n        sc["identity_probe"] = ident\n',
    '    if ident is not None:\n        sc["identity_probe"] = ident\n'
    '    if a.w_act_cons > 0.0:                                              # PREREG_V8F_PROOF_ADD157: lever-ON arms only\n'
    '        sc["act_cons_probe"] = acp\n'
    '        sc["act_cons"] = info["act_cons"]\n')
# 9. the loop
rep('    lead_on = cfg.lead_head == "on"                                # PREREG_LEVELHEAD_A2: off (the default) = the loop runs no new line\n',
    '    lead_on = cfg.lead_head == "on"                                # PREREG_LEVELHEAD_A2: off (the default) = the loop runs no new line\n'
    '    ac_on = a.w_act_cons > 0.0                                     # PREREG_V8F_PROOF_ADD157: off (the default) = the loop runs no new line\n'
    '    ac_tot = {"n_valid": 0.0, "term_sum": 0.0, "steps": 0}\n')
rep('            b = to_dev(b, dev)\n',
    '            if ac_on:                                                  # PREREG_V8F_PROOF_ADD157: the window lead gaps (every stage that rewrites the logged state is refused with the lever on)\n'
    '                b["ac_gap"] = act_cons_stage(b, ACL)\n'
    '            b = to_dev(b, dev)\n')
rep('                T = out["terms"]\n                if not torch.isfinite(T["total"]):\n',
    '                T = out["terms"]\n'
    '                if ac_on:                                              # PREREG_V8F_PROOF_ADD157: ONE call adds W x term to the total (ACR.apply_act_cons; offsets from a dedicated generator)\n'
    '                    d_ac = ACR.draw_offsets(a.seed, step, int(b["frame_ok"].shape[0]), a.act_cons_max)\n'
    '                    ACR.apply_act_cons(T, model, out, b, a.w_act_cons, d_ac, a.act_cons_max, probe_ac)   # <- the loop\'s ONE call (a mutation deletes it: the guard below goes RED)\n'
    '                    if "act_cons" not in T:\n'
    '                        raise SystemExit(f"ZZACT-CONS-NOT-APPLIEDZZ step {step}: --w-act-cons {a.w_act_cons} but the loop did not apply the term (no act_cons key in the step\'s terms)")\n'
    '                    ac_tot["n_valid"] += float(T["act_cons_n"])\n'
    '                    ac_tot["term_sum"] += float(T["act_cons"])\n'
    '                    ac_tot["steps"] += 1\n'
    '                if not torch.isfinite(T["total"]):\n')
# 10. summary
rep('    if enc is not None:\n        summary["encoder"] = "lora"\n',
    '    if ac_on:                                                              # PREREG_V8F_PROOF_ADD157: the lever-ON arm\'s run record (a flag-off summary.json keeps its key set)\n'
    '        summary["w_act_cons"], summary["act_cons_max"], summary["act_cons_probe_sha256"] = a.w_act_cons, a.act_cons_max, info["act_cons"]["act_cons_probe_sha256"]\n'
    '        summary["act_cons_n_valid"], summary["act_cons_term_mean"] = ac_tot["n_valid"], ac_tot["term_sum"] / max(ac_tot["steps"], 1)\n'
    '    if enc is not None:\n        summary["encoder"] = "lora"\n')
open(dst, "w", encoding="utf-8", newline="").write(s)
print("stage-1 written", hashlib.sha256(s.encode()).hexdigest())
