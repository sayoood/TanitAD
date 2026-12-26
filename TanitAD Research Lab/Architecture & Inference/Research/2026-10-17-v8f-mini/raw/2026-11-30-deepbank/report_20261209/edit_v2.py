"""edit_v2.py (MM, 2026-12-09): report v2 after the L2B read (B-NO-EFFECT) and the dv_hat diagnostic. Exact, asserted replacements."""
import os
HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")


def edit(path, pairs):
    s = open(path, encoding="utf-8").read()
    for a, b in pairs:
        assert s.count(a) == 1, (path, s.count(a), a[:80])
        s = s.replace(a, b)
    open(path, "w", encoding="utf-8", newline="\n").write(s)


edit(HERE + "/build_report_data.py", [
    ('          "T9 DAgger dose p 0.5 (D1)": dict(ci(do["D_T9"]), name=do["name"])},',
     '          "T9 DAgger dose p 0.5 (D1)": dict(ci(do["D_T9"]), name=do["name"]),\n'
     '          "L2B along head on h (B-h)": dict(ci(J(NR + "l2b/RESULT_L2B.json")["D_B"]), name=J(NR + "l2b/RESULT_L2B.json")["name"])},'),
    ('bf = J(NR + "dose/BESIDE_FAMILIES.json")', 'bf = J(NR + "l2b/BESIDE_FAMILIES.json")'),
    ('ae = bf["aged_engine"]["pairs"]["aged:T9_minus_T6"]\nfam["aged:T9_minus_T6"]["families"]["STRATEGIC"] = ae["families"].get("STRATEGIC")\n'
     'fam["aged:T9_minus_T6"]["strategic_cells"] = {k: v for k, v in ae["cells"].items() if k.startswith("STRATEGIC")}\n'
     'fam["fresh:T9_minus_T6"]["families"]["STRATEGIC"] = bf["aged_engine"]["fresh_strategic_families"]["fresh:T9_minus_T6"]\n'
     'fam["fresh:T9_minus_T6"]["strategic_cells"] = bf["aged_engine"]["fresh_strategic_cells"]["fresh:T9_minus_T6"]\n'
     'out["families_T9"] = {"src": "next_recov/dose/BESIDE_FAMILIES.json", "note": bf["note"], "pairs": fam}',
     'ae = bf["aged_engine"]["pairs"]["aged:L2B_minus_T6"]\nfam["aged:L2B_minus_T6"]["families"]["STRATEGIC"] = ae["families"].get("STRATEGIC")\n'
     'fam["fresh:L2B_minus_T6"]["families"]["STRATEGIC"] = bf["aged_engine"]["fresh_strategic_families"]["fresh:L2B_minus_T6"]\n'
     'fam["fresh:L2B_minus_T6"]["strategic_cells"] = bf["aged_engine"]["fresh_strategic_cells"]["fresh:L2B_minus_T6"]\n'
     'out["families_T9"] = {"src": "next_recov/l2b/BESIDE_FAMILIES.json", "note": bf["note"], "pairs": fam}\n'
     'out["dvhat"] = dict(J(NR + "l2b/diag/DIAG_DVHAT.json"), src="next_recov/l2b/diag/DIAG_DVHAT.json (MM diagnostic, 20 grid clips per seed, not pre-registered)")\n'
     'out["along"]["beta"]["L2B"] = J(NR + "l2b/RESULT_L2B.json")["beside_names_nothing"]["beta_on_dv_times_t_k"]["L2B"]["beta"]'),
])

T = HERE + "/template.html"
edit(T, [
    ('<h1>The planner keeps 95&nbsp;% of its speed gap. The head built to close it is trained and under test.</h1>',
     '<h1>The speed head trained but stayed silent: it outputs 1&nbsp;% of the gap it was built to close.</h1>'),
    ('The next lever, an along head that reads the planner\'s own input <i>h</i>, finished training today on both seeds. Its read restarted after a memory stall and is running now.</p>',
     'The along head on the planner\'s read <i>h</i> trained on both seeds, and its read finished on 12-09: <b>B-NO-EFFECT</b>, −0.035 m. A replay of its output shows why: it barely speaks, because only about 9&nbsp;% of training rows carry the gap. The next arm moves the head to T9\'s dose, where the gap is in half the rows.</p>'),
    ('<div class="key"><div class="num">__H__</div><p>ΔR² of the coming 6 s speed change carried by <i>h</i> beyond the kinematics. This is why the new head reads <i>h</i>.</p></div>',
     '<div class="key"><div class="num">__D_L2B__ m</div><p>The along head, L2B − T6. CI __D_L2B_CI__. B-NO-EFFECT; every control passes; all four families NOT-SEPARATED on aged starts.</p></div>'),
    ('<div class="key"><div class="num">1,271/1,271</div><p>Windows that re-roll bit for bit in the full-set control. The 64-window control failed (53 of 64).</p></div>',
     '<div class="key"><div class="num red">__RATIO__ %</div><p>The head\'s median output against the median speed gap it should cancel (__DVH__ vs __GAP__ m/s, seed 0). MM diagnostic, not pre-registered.</p></div>'),
    ("r1.push({label:'L2B along head on h',short:'L2B',bold:true,pending:'read running · no data yet'});\n", ""),
    ("+'<tr><td>L2B along head</td><td colspan=\"4\">read running</td></tr></tbody>';", "+'</tbody>';"),
    ('<h2>Fig. 4 · The head trained, and moves the training error a little</h2>', '<h2>Fig. 4 · The head trained, but barely speaks</h2>'),
    ('After training the head\'s last layer is non-zero in both checkpoints, and all 256 trainable tensors have optimizer state.</p>',
     'After training the head\'s last layer is non-zero in both checkpoints, and all 256 trainable tensors have optimizer state.</p>\n'
     '<p class="cap"><b>What the head outputs in a rollout</b> (median |·|, m/s; replay of the argv of record on 20 grid clips, 1,080 values per seed) against the speed gap it should cancel:</p>\n<div class="rows" id="f4b"></div>'),
    ("const P=D.families_T9.pairs;", "const P=D.families_T9.pairs;const PA='aged:L2B_minus_T6',PF='fresh:L2B_minus_T6';"),
    ("for(const [pk,hol] of [['aged:T9_minus_T6',false],['fresh:T9_minus_T6',true]])", "for(const [pk,hol] of [[PA,false],[PF,true]])"),
    ("(P['fresh:T9_minus_T6'].strategic_cells||[])", "(P[PF].strategic_cells||[])"),
    ("const fa=P['aged:T9_minus_T6'].families,ff=P['fresh:T9_minus_T6'].families;", "const fa=P[PA].families,ff=P[PF].families;"),
    ("STRATEGIC is reported in full. The aged STRATEGIC cells were not kept in this artifact, so only the family verdict is shown for them. T9 lowers lateral error clearly (yaw rate) but worsens the fresh-start tactical track and speed cells, so its fresh guard lists three worse cells.';",
     "STRATEGIC is reported in full: the fresh goal-point cells are drawn; the aged STRATEGIC family verdict comes from the engine, whose cells this artifact does not keep. The head changes nothing beyond the seed spread except one fresh lateral cell, yaw-rate MAE, which is better. The fresh guard lists no worse cell.';"),
    ('<h2>Fig. 6 · Four families on the last finished read, T9 − T6</h2>', '<h2>Fig. 6 · Four families on the L2B read, L2B − T6</h2>'),
    ('<h2>Fig. 7 · The read, step by step (UTC)</h2>', '<h2>Fig. 7 · The read, step by step (hours from 12-08 16:12 UTC)</h2>'),
    ('<p class="cap">The read waits for 11 GiB of free commit memory before each step. From 16:48 to 21:27 it waited 4.6 hours (red hatching).</p>',
     '<p class="cap">The read waits for 11 GiB of free commit memory before each step. It waited 4.6 h and then 6.2 h (red hatching); the reboot on 12-09 stopped it, and the relaunch kept every finished step. About 1.2 h of the 26 h was work.</p>'),
    ('<p class="cap">Left to run: 4 primary rollouts, 4 blind rollouts, 2 replays, the four-family engine and the read itself. The 4 T6 blind rollouts took 410–450 s each, so about 1.5–2 h remains if memory stays free.</p>',
     '<p class="cap">Done 12-09 18:23 UTC: READS_DONE, exit code 0.</p>'),
    ('<h2>What happens when the read ends</h2>', '<h2>What comes next</h2>'),
    ('<p class="cap">You pre-approved the next arm for whichever name the read gives. Each row is 2 arms, about 0.75 dev-box GPU-h. Each passes its own frozen prereg and the launch gate first.</p>',
     '<p class="cap">The read named B-NO-EFFECT, whose pre-approved next arm is B-a. The replay says B-a would see the same diluted signal, so the card asks you to choose. Each option is 2 arms on the dev box, then a ~3 h CPU read.</p>'),
    ('<thead><tr><th>Read name</th><th>Meaning</th><th>Next arm, now pre-approved</th></tr></thead><tbody>\n'
     '<tr><td><b>B-LOWERS</b></td><td>whole interval left of −1.0 m, below −F, both seeds below zero</td><td>fresh-start guard, then B-v (the head on the velocity token)</td></tr>\n'
     '<tr><td><b>B-NO-EFFECT</b></td><td>interval inside ±1.0 m</td><td>B-a: constant-acceleration form, plan + (½·â·t², 0)</td></tr>\n'
     '<tr><td><b>B-RAISES</b></td><td>whole interval right of +1.0 m</td><td>B-a, same form</td></tr>\n'
     '<tr><td><b>UNRESOLVED</b></td><td>none of the above</td><td>a third seed of L2B</td></tr>',
     '<thead><tr><th>Option</th><th>What changes</th><th>Cost</th><th>Status</th></tr></thead><tbody>\n'
     '<tr><td><b>B-hd</b> (recommended)</td><td>the L2B head at T9\'s dose 0.5; control T9; no new code</td><td>~0.7 GPU-h</td><td>needs your go</td></tr>\n'
     '<tr><td><b>B-a</b></td><td>constant-acceleration form, plan + (½·â·t², 0), at dose 0.1; control T6</td><td>~0.5 GPU-h + a code patch</td><td>pre-approved</td></tr>\n'
     '<tr><td><b>B-s</b></td><td>the head gets its own loss toward the recovery speed</td><td>~0.7 GPU-h + a loss patch</td><td>needs your go</td></tr>'),
    ("const G=[['Start, argv check','16:12','16:14','',''],['Gate: C1-full compare','16:14','16:15','','1,271/1,271 exact'],['T6 blind rollouts ×4','16:15','16:47','','camera-frozen and band-off; 410–450 s each'],['Wait for free memory','16:48','21:27','wait','4.6 h below 11 GiB free commit'],['L2B rollouts ×4','21:27','22:15','','aged and fresh, both seeds; running'],['L2B blind ×4, replays ×2','22:15','23:15','todo','not started'],['Engine and read','23:15','23:40','todo','not started']];",
     "const G=[['Gate and T6 blind ×4','0','0.58','','argv check, C1-full 1,271/1,271, 4 blind rollouts'],['Memory wait 1','0.6','5.25','wait','16:48–21:27 UTC, 4.6 h'],['L2B rollouts ×4','5.25','5.78','','aged and fresh, both seeds'],['L2B blind ×4 + replays','5.78','6.33','','21:59–22:32 UTC'],['Memory wait 2','6.33','12.58','wait','22:32–04:47 UTC, until the reboot'],['Machine off / idle','12.58','25.77','todo','reboot 04:47 UTC; relaunch 17:58 UTC'],['Replays, engine, read','25.77','26.18','','17:58–18:23 UTC, READS_DONE']];"),
    ("const t0=16*60+12.5,t1=23*60+45;", "const t0=0,t1=26.2;"),
    ("const hm=s=>{const [h,m]=s.split(':').map(Number);return h*60+m};", "const hm=s=>Number(s);"),
    ("${esc(`${n}: ${a}–${b} UTC${k==='todo'?' (estimate)':''}\\n${t}`)}", "${esc(`${n}: hour ${a}–${b}\\n${t}`)}"),
    ("<span>16:12</span><span>20:00</span><span>23:45</span>", "<span>0 h</span><span>12 h</span><span>26 h</span>"),
    ("// Fig 5", "// Fig 4b\n{const V=D.dvhat,rows=[['head output, s0',V.dvhat_L2B_s0.abs_p50,'red'],['speed gap, s0',V.gap_L2B_s0.abs_p50,''],['head output, s1',V.dvhat_L2B_s1.abs_p50,'red'],['speed gap, s1',V.gap_L2B_s1.abs_p50,'']];\n"
     "document.getElementById('f4b').innerHTML=rows.map(([n,v,k])=>`<div class=\"row\" data-tip=\"${esc(`${n}: median |·| ${v.toFixed(3)} m/s`)}\"><span>${esc(n)}</span><span class=\"track\"><span class=\"bar ${k}\" style=\"width:${Math.max(0.6,v/1.5*100)}%\"></span></span><span style=\"text-align:right;white-space:nowrap\">${v.toFixed(3)}</span></div>`).join('')+'<p class=\"small mute\" style=\"margin:2px 0 0\">Scale 0–1.5 m/s.</p>';}\n// Fig 5"),
])

M = HERE + "/make_report.py"
edit(M, [
    (', "__H__": f"{d[\'probe_h\'][\'dR2_mean\']:.2f}",', ','),
    ('"__BETA__", "__H__", "__FDE0__"', '"__BETA__", "__D_L2B__", "__FDE0__"'),
    ('"__FDE0__": sg(l10(0), 3) + " m", "__FDE1__": sg(l10(1), 3) + " m",',
     '"__FDE0__": sg(l10(0), 3) + " m", "__FDE1__": sg(l10(1), 3) + " m",\n'
     '    "__D_L2B__": sg(A["D"]["L2B along head on h (B-h)"]["D"], 3).replace("+", ""),\n'
     '    "__D_L2B_CI__": "[{}, {}] m".format(sg(A["D"]["L2B along head on h (B-h)"]["lo"], 3), sg(A["D"]["L2B along head on h (B-h)"]["hi"], 3)),\n'
     '    "__RATIO__": "{:.1f}".format(100 * d["dvhat"]["ratio_s0"]["abs_p50_dvhat_over_abs_p50_gap"]),\n'
     '    "__DVH__": "{:.3f}".format(d["dvhat"]["dvhat_L2B_s0"]["abs_p50"]), "__GAP__": "{:.2f}".format(d["dvhat"]["gap_L2B_s0"]["abs_p50"]),'),
])
print("edited")
