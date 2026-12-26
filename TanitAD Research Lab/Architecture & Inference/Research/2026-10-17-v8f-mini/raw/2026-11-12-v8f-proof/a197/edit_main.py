import sys
p = sys.argv[1]
s = open(p, encoding="utf-8", newline="").read()
def rep(old, new, n=1):
    global s
    c = s.count(old)
    assert c == n, (c, old[:80])
    s = s.replace(old, new)
rep('''        raise SystemExit(f"ZZDVB-REFUSEDZZ lead-head: {e}")
    levers = model.built_levers()
''', '''        raise SystemExit(f"ZZDVB-REFUSEDZZ lead-head: {e}")
    try:
        osp = o_speed_clamp_probe(model, probe, cfg)      # H-V8F-PROOF-292: G-LIVE; the BUILT bound moves O's plan on every row above it and on no other, the controls (bound above every row, P10's prior) read EXACTLY 0.0 (off: nothing runs)
    except (AssertionError, ValueError) as e:
        raise SystemExit(f"ZZDVB-REFUSEDZZ o-speed-clamp: {e}")
    levers = model.built_levers()
''')
rep('''        sc["lead_labels"] = info["lead_labels"]
    if ident is not None:''', '''        sc["lead_labels"] = info["lead_labels"]
    if cfg.o_speed_feat_clamp is not None:                              # H-V8F-PROOF-292: lever-ON arms only (a flag-off selfcheck.json keeps its key set)
        sc["o_speed_clamp_probe"] = osp
    if ident is not None:''')
rep('''    launch_int = {"rows": 0, "eligible": 0, "n": 0}                # ... and since the last log line
''', '''    launch_int = {"rows": 0, "eligible": 0, "n": 0}                # ... and since the last log line
    ospeed_on = cfg.o_speed_feat_clamp is not None                 # H-V8F-PROOF-292: off (the default) = the loop runs no new line
    ospeed_tot = {"rows": 0, "over": 0}                            # ... run totals: rows seen, rows whose speed at O's tick (the batch the loss receives) is above the bound; carried in the checkpoint of an arm that has the lever ON only
''')
rep('''        launch_tot.update(ck.get("launch_totals") or {})
''', '''        launch_tot.update(ck.get("launch_totals") or {})
        ospeed_tot.update(ck.get("o_speed_clamp_totals") or {})
''')
rep('''"argv_sha": argv_sha(argv), "cfg": cfg.__dict__, "p10_path"''', '''"argv_sha": argv_sha(argv), "cfg": M.ckpt_cfg(cfg), "p10_path"''')
rep('''        if launch_on:                                                   # lever-ON arms only: a flag-off checkpoint keeps its key set
            blob["launch_totals"] = dict(launch_tot)
''', '''        if launch_on:                                                   # lever-ON arms only: a flag-off checkpoint keeps its key set
            blob["launch_totals"] = dict(launch_tot)
        if ospeed_on:                                                   # H-V8F-PROOF-292: lever-ON arms only (cfg carries o_speed_feat_clamp then, M.ckpt_cfg)
            blob["o_speed_clamp_totals"] = dict(ospeed_tot)
''')
rep('''                b["lead_y"], b["lead_has"], b["lead_near"] = lead_lab
            b = to_dev(b, dev)
''', '''                b["lead_y"], b["lead_has"], b["lead_near"] = lead_lab
            if ospeed_on:                                          # H-V8F-PROOF-292: count the rows the model's bound acts on (the bound itself is applied INSIDE the model, V8FMini.run_o)
                ospeed_tot["rows"] += int(b["p10f"].shape[0])
                ospeed_tot["over"] += int((b["p10f"][:, -1, 0] > cfg.o_speed_feat_clamp).sum())
            b = to_dev(b, dev)
''')
rep('''    if enc is not None:
        summary["encoder"] = "lora"
''', '''    if ospeed_on:                                                          # H-V8F-PROOF-292: the lever-ON arm's run record (a flag-off summary.json keeps its key set)
        summary["o_speed_feat_clamp"] = cfg.o_speed_feat_clamp
        summary["o_speed_clamp_rows"], summary["o_speed_clamp_over"] = ospeed_tot["rows"], ospeed_tot["over"]
        summary["o_speed_clamp_share"] = (ospeed_tot["over"] / ospeed_tot["rows"]) if ospeed_tot["rows"] else None
    if enc is not None:
        summary["encoder"] = "lora"
''')
open(p, "w", encoding="utf-8", newline="").write(s)
print("edited")
