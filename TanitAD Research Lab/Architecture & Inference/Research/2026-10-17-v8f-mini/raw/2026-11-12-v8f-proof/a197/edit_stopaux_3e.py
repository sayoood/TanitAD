"""a197 run tree (3e264bbf + clamp): test_v8f_stopaux's key-set test reads the checkpoint cfg through M.ckpt_cfg
(the function the trainer now calls) and allows the clamp's off-only field. argv: <tree3e>"""
import sys
p = f"{sys.argv[1]}/stack/tests/test_v8f_stopaux.py"
s = open(p, encoding="utf-8", newline="").read()
reps = [
    ('    kept = {k for k in cfg.__dict__ if cfg.stop_aux == "on" or k not in M.STOPAUX_CFG_FIELDS}\n',
     '    kept = set(M.ckpt_cfg(cfg))                                  # a197: the trainer records M.ckpt_cfg(cfg)\n'),
    ('set(cfg.__dict__) - base_fields == set(M.STOPAUX_CFG_FIELDS)\n',
     'set(cfg.__dict__) - base_fields == set(M.STOPAUX_CFG_FIELDS) | set(M.OSPEED_CFG_FIELDS)\n'),
    ('    assert {k for k in on.__dict__ if on.stop_aux == "on" or k not in M.STOPAUX_CFG_FIELDS} == base_fields | set(M.STOPAUX_CFG_FIELDS)\n',
     '    assert set(M.ckpt_cfg(on)) == base_fields | set(M.STOPAUX_CFG_FIELDS)\n'),
]
for a, b in reps:
    assert s.count(a) == 1, a[:70]
    s = s.replace(a, b)
open(p, "w", encoding="utf-8", newline="").write(s)
print("ok")
