import io, sys
root = sys.argv[1]
for f, name in (("tests/test_v8f_flat.py", "PRE_FLAT_OFF"), ("tests/test_v8f_oacc.py", "PRE_OACC_OFF")):
    p = root + "/" + f
    s = io.open(p, encoding="utf-8", newline="").read()
    o1 = '"lead_head": "off", "w_lead": 0.0, "aux_cond": "add"}\n'
    i = s.index(name + " = {")
    j = s.index(o1, i)
    assert s.count(name + " = {") == 1
    s = s[:j] + '"lead_head": "off", "w_lead": 0.0, "aux_cond": "add", "o_speed_feat_clamp": None}      # o_speed_feat_clamp: H-V8F-PROOF-292 (None = no bound on O\'s ego-speed features)\n' + s[j + len(o1):]
    o2 = 'OFF_ABSENT_FROM_BUILT = ("level_head", "w_level", "lead_head", "w_lead", "aux_cond")\n'
    assert s.count(o2) == 1
    s = s.replace(o2, 'OFF_ABSENT_FROM_BUILT = ("level_head", "w_level", "lead_head", "w_lead", "aux_cond", "o_speed_feat_clamp")      # + o_speed_feat_clamp: reported by built_levers() only when set\n')
    io.open(p, "w", encoding="utf-8", newline="").write(s)
    print("edited", f)
