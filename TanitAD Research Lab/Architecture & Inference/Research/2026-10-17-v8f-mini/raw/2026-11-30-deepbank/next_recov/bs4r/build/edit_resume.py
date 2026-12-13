"""edit_resume.py -- 2026-12-13: the read driver's replay step uses offset_replay_resume.py and memory stops no longer end the sequence after six; the keyed driver uses --key."""
P = "F:/TanitAD-scratch/rollhist/deepbank/next_recov/bs4r/run_bs4_read.py"
s = open(P, encoding="utf-8", newline="").read()
def once(s, a, b):
    assert s.count(a) == 1, (s.count(a), a[:60]); return s.replace(a, b)
s = once(s, "a.wait_mem_s, env=env, log=log, on_retry=lambda e: (rec[\"steps\"].append({\"step\": step, \"memory_retry\": e}), dump()))",
         "a.wait_mem_s, tries=MEM_TRIES, cool_s=MEM_COOL_S, env=env, log=log, on_retry=lambda e: (rec[\"steps\"].append({\"step\": step, \"memory_retry\": e}), dump()))")
s = once(s, '[PY, "-I", NR + "/offset_replay.py", f"{a.out_root}/I10{kind}_{FORM[\'aged\']}_s{k}/argv.txt", outd, recf], lf, a.start_gib, mem=True, env=env_rep, cwd=NR)',
         '[PY, "-I", NR + "/offset_replay_resume.py", f"{a.out_root}/I10{kind}_{FORM[\'aged\']}_s{k}/argv.txt", outd, recf], lf, a.start_gib, mem=True, env=env_rep, cwd=NR)      # offset_replay.py that keeps the batches a stopped run finished (proof: build/resume_proof.py)')
s = once(s, "def n_rec(path):", "MEM_TRIES, MEM_COOL_S = 40, 120          # 2026-12-13: r7_gate's default of 6 tries, 600 s apart, ended the sequence while other sessions' jobs took 3 GB for seconds at a time\n\n\ndef n_rec(path):")
open(P, "w", encoding="utf-8", newline="").write(s)
Q = "F:/TanitAD-scratch/rollhist/deepbank/next_recov/dvkey/run_dvkey.py"
t = open(Q, encoding="utf-8", newline="").read()
t = once(t, '[PY, "-I", D + "/dvkey.py", av, f"{T}/{tag}", rec, *extra]', '[PY, "-I", *([D + "/dvkey.py"] if extra else [H + "/offset_replay_resume.py"]), av, f"{T}/{tag}", rec, *(extra or ["--key"])]')
t = once(t, "    for att in range(8):\n", "    for att in range(40):                                                            # 8 until 2026-12-13; the full replays keep their finished batches (offset_replay_resume.py --key), so a stop costs only the batch in hand\n")
t = once(t, "pause 600 s\"); time.sleep(600); continue\n        t = open(lg", "pause 120 s (600 until 2026-12-13)\"); time.sleep(120); continue\n        t = open(lg")
open(Q, "w", encoding="utf-8", newline="").write(t)
print("ok")
