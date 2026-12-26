import ast
BS = chr(92)
P = "F:/TanitAD-scratch/compose_fix/tmp/run_mutations.py"
t = open(P, encoding="utf-8", newline="").read()


def rep(old, new):
    global t
    assert t.count(old) == 1, (t.count(old), old[:90])
    t = t.replace(old, new)


rep('"F:' + BS * 2 + 'TanitAD-scratch' + BS * 2 + 'compose_tmp' + BS * 2 + 'btm"', '"F:' + BS * 2 + 'TanitAD-scratch' + BS * 2 + 'compose_fix' + BS * 2 + 'tmp' + BS * 2 + 'btm"')
# M16: the checkpoint line now also carries the stream
rep("""[(TRAIN, 'blob["ego_perturb_with_dagger"], blob["ego_dagger_overlap"] = True, dict(ov_tot)', "pass")]""",
    """[(TRAIN, 'blob["ego_perturb_with_dagger"], blob["ego_dagger_overlap"], blob["ego_perturb_stream"] = True, dict(ov_tot), ego.stream', "pass")]""")
NEWB = "equal_seeds_every_sample or selection_uniforms_are_not_one_stream or box2_shape"
NL = BS + "n"                      # the two characters backslash-n, as they must appear in the harness's source
new = f'''    # ---- 2026-10-28 compose_fix: the perturbation's stream is independent of the swap's (the box-2 defect). BEHAVIOURAL kills (NEWB = the tests that MEASURE the draws) matter most for the first three.
    ("M17a_stream_not_set_by_the_stage", "STREAM SEPARATION REMOVED: the composed stage does not set the perturbation's stream (the perturber stays on the swap's formula)", [(TRAIN, "self.ego.stream = D.EGO_PERTURB_COMPOSED_STREAM", "self.ego.stream = 0")], "{NEWB}"),
    ("M17b_stream_set_and_recorded_but_not_mixed", "STREAM SEPARATION REMOVED, RECORD INTACT: the stream is set, gated and recorded as 1, but _seed_of ignores it (the 'recorded but dead' form: only the draws can see it)", [(DATA, "        if not self.stream:{NL}            return base", "        if True:{NL}            return base")], "{NEWB}"),
    ("M17c_stream_constant_zeroed", "the composed stream constant is 0: the stage, the gate (needs 0) and the record all agree on 'no separation'", [(DATA, "EGO_PERTURB_COMPOSED_STREAM = 1{NL}", "EGO_PERTURB_COMPOSED_STREAM = 0{NL}")], "{NEWB} or seed_of_stream_zero"),
    ("M17d_stream_ignores_the_step", "the stream's seed ignores the step (every step draws the same uniforms)", [(DATA, 'f"ego_perturb_stream/{{self.stream}}/{{base}}"', 'f"ego_perturb_stream/{{self.stream}}/{{self.seed}}"')], "seed_of_stream_zero"),
    ("M17e_stream_not_recorded", "levers.ego_perturb_stream is not what was built", [(TRAIN, 'levers["ego_perturb_stream"] = comp.ego.stream', 'levers["ego_perturb_stream"] = 0')], "run_record_names_the_perturbation_stream"),
    ("M17f_gdvb_stream_readback_deleted", "delete the G-DVB read-back of the perturbation's stream", [(TRAIN, "    if comp.ego.stream != want_stream:", "    if False:")], "not_on_the_declared_stream"),
    ("M17g_resume_guard_deleted", "delete the resume guard: a pre-separation composed checkpoint continues on another generator", [(TRAIN, 'if comp.on and int(ck.get("ego_perturb_stream", 0)) != ego.stream:', "if False:")], "not_resumed_on_another_generator"),
    ("M17h_stream_not_in_checkpoint", "the composed checkpoint does not carry the stream (the resume guard then reads 0)", [(TRAIN, 'blob["ego_perturb_with_dagger"], blob["ego_dagger_overlap"], blob["ego_perturb_stream"] = True, dict(ov_tot), ego.stream', 'blob["ego_perturb_with_dagger"], blob["ego_dagger_overlap"], blob["ego_perturb_stream"] = True, dict(ov_tot), 0')], "run_record_names_the_perturbation_stream"),
]
'''
marker = "]\n\n\ndef sha(p):"
assert t.count(marker) == 1
t = t.replace(marker, new + "\n\ndef sha(p):")
ast.parse(t)
assert "\x08" not in t and "\t" not in new
open(P, "w", encoding="utf-8", newline="").write(t)
print("patched; M17 rows:", t.count('("M17'))
