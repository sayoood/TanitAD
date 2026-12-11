"""One-off: apply the B1 / D12 edit (--vagt-backbone judged `built`) to vagt_train.py, vagt_gate.py and tests/test_vagt_gate.py. Refuses if already applied."""
B = "E:/Projects/TanitAD-artifacts/vagt/build/"


def edit(path, pairs):
    s = open(B + path, encoding="utf-8", newline="").read()
    crlf = "\r\n" in s
    s = s.replace("\r\n", "\n")
    for a, b in pairs:
        assert s.count(a) == 1, (path, s.count(a), a[:80])
        s = s.replace(a, b)
    open(B + path, "w", encoding="utf-8", newline="").write(s.replace("\n", "\r\n") if crlf else s)
    print("edited", path, "crlf", crlf)


# ---------------------------------------------------------------- trainer: record the built trunk's backbone (+ the checkpoint meta's, when it names one)
edit("vagt_train.py", [
    ('        model, meta, ckpt_sha = VT.load_trunk(_TrunkCfg(cfg), device, os.environ.get("VAGT_TEST_MODEL_CFG") if gate_mode else None)\n',
     '        test_cfg = os.environ.get("VAGT_TEST_MODEL_CFG") if gate_mode else None\n'
     '        if arm == "vagt_dvb_backbone_drift" and test_cfg:             # deliberate regression: the trunk is built as a different backbone than the argv names\n'
     '            test_cfg = json.dumps({**json.loads(test_cfg), "backbone": "vitb16" if cfg.backbone != "vitb16" else "vits16"})\n'
     '        model, meta, ckpt_sha = VT.load_trunk(_TrunkCfg(cfg), device, test_cfg)\n'),
    ('"ckpt_sha256": ckpt_sha, "trunk_state_sha256": trunk_before,\n',
     '"ckpt_sha256": ckpt_sha, "trunk_state_sha256": trunk_before,\n'
     '             "backbone": model.cfg.backbone, "ckpt_meta_backbone": meta.get("backbone"),\n'),
])

# ---------------------------------------------------------------- gate: judge it `built`
edit("vagt_gate.py", [
    ('"vagt_backbone": "free", "vagt_workers": "free"', '"vagt_backbone": "built", "vagt_workers": "free"'),
    ('"label_derange", "head_params", "head_params_in_optimiser", "trunk_params_in_optimiser", "trunk_params_requiring_grad", "ckpt_sha256", "exclude_sha256", "include_sha256")}',
     '"label_derange", "head_params", "head_params_in_optimiser", "trunk_params_in_optimiser", "trunk_params_requiring_grad", "ckpt_sha256", "exclude_sha256", "include_sha256",\n'
     '                                           "backbone", "ckpt_meta_backbone")}'),
    ('    ld, ldn = b.get("label_derange") or {}, ns.vagt_label_derange\n',
     '    reasons.extend(backbone_reasons(ns.vagt_backbone, b))\n'
     '    ld, ldn = b.get("label_derange") or {}, ns.vagt_label_derange\n'),
    ('def check_dvb(prof: dict, argv: list, work: Path, data: dict, arm=None, rehearsal=False) -> dict:\n',
     'def backbone_reasons(argv_backbone, built: dict) -> list:\n'
     '    """D12: `--vagt-backbone` is judged `built`.  The argv value must equal the BUILT trunk\'s backbone (built.json `backbone` = model.cfg.backbone) and, when the checkpoint\'s meta names one\n'
     '    (`ckpt_meta_backbone`), the checkpoint meta\'s.  A built.json that records no backbone is itself a failure (the fact must be carried)."""\n'
     '    out = []\n'
     '    if built.get("backbone") is None:\n'
     '        out.append("G-DVB backbone: built.json records no backbone (the built fact is missing)")\n'
     '    elif built["backbone"] != argv_backbone:\n'
     '        out.append(f"G-DVB backbone: argv {argv_backbone!r} != built {built[\'backbone\']!r}")\n'
     '    m = built.get("ckpt_meta_backbone")\n'
     '    if m is not None and m != argv_backbone:\n'
     '        out.append(f"G-DVB backbone: argv {argv_backbone!r} != the checkpoint meta\'s {m!r}")\n'
     '    return out\n\n\n'
     'def check_dvb(prof: dict, argv: list, work: Path, data: dict, arm=None, rehearsal=False) -> dict:\n'),
    ('| vagt_dvb_weight_drift (a loss weight differs from the argv)\n',
     '| vagt_dvb_weight_drift (a loss weight differs from the argv)\n'
     '          | vagt_dvb_backbone_drift (D12: the trunk is built as a different backbone than --vagt-backbone names)\n'),
])

# ---------------------------------------------------------------- tests
edit("tests/test_vagt_gate.py", [
    ('        must(F, 8, "G-DVB", "vagt_dvb_fut_dropped")\n',
     '        must(F, 8, "G-DVB", "vagt_dvb_fut_dropped")\n'
     '        must(F, 0, "G-DVB", "vagt_dvb_backbone_drift")\n'
     '        ev = run_arm(F, 0, ["G-DVB"])\n'
     '        check("DVB backbone is `built` (D12): the profile judges --vagt-backbone built and the built fact is carried", VG.DVB["vagt_backbone"] == "built" and "backbone" in (ev.get("G-DVB", {}).get("details", {}).get("built", {}) or {}),\n'
     '              str(VG.DVB["vagt_backbone"]))\n'
     '        BR = VG.backbone_reasons\n'
     '        check("DVB backbone unit: equal argv/built/meta -> no reason", BR("vitl16", {"backbone": "vitl16", "ckpt_meta_backbone": "vitl16"}) == [] and BR("vitl16", {"backbone": "vitl16", "ckpt_meta_backbone": None}) == [])\n'
     '        check("DVB backbone unit regression: argv != built -> reason; argv != ckpt meta -> reason; no built fact -> reason",\n'
     '              len(BR("vitl16", {"backbone": "vitb16"})) == 1 and len(BR("vitl16", {"backbone": "vitl16", "ckpt_meta_backbone": "vits16"})) == 1 and len(BR("vitl16", {})) == 1)\n'),
])
