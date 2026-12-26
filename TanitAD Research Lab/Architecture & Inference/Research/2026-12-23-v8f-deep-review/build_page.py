"""Builds index.html (the v8F deep review page) from the content below. Usage: python -I -X utf8 build_page.py OUT.html
Every number is quoted from a register row, the model registry or a banked PDF; the row is named next to it."""
import sys

M = "−"


def num(x, nd):
    return f"{x:+.{nd}f}".replace("-", M)


def forest(rows, lo, hi, ticks, nd, unit):
    f = lambda v: (v - lo) / (hi - lo) * 100
    out = ['<div class="forest" role="table">']
    for lab, sub, p, a, b in rows:
        sep = a > 0 or b < 0
        cls = "sep" if sep else "ns"
        val = f"{num(p, nd)} [{num(a, nd)}, {num(b, nd)}]"
        out.append(
            f'<div class="fr" role="row" title="{lab}: {val} {unit}"><div class="fl" role="cell">{lab}<small>{sub}</small></div>'
            f'<div class="ft" role="cell" aria-hidden="true"><i class="zero" style="left:{f(0):.2f}%"></i>'
            f'<i class="ci {cls}" style="left:{f(a):.2f}%;width:{f(b) - f(a):.2f}%"></i><i class="pt {cls}" style="left:{f(p):.2f}%"></i></div>'
            f'<div class="fv" role="cell">{val}<small>{"separated" if sep else "not separated"}</small></div></div>')
    out.append('<div class="fr axis" aria-hidden="true"><div class="fl"></div><div class="ft">'
               + "".join(f'<span style="left:{f(t):.2f}%">{num(t, 1) if t else "0"}</span>' for t in ticks) + '</div><div class="fv"></div></div></div>')
    return "".join(out)


def dots(rows, lo, hi, ticks):
    f = lambda v: (v - lo) / (hi - lo) * 100
    out = ['<div class="forest dots" role="table">']
    for lab, sub, v, who in rows:
        out.append(
            f'<div class="fr" role="row" title="{lab}: {v:.4g}"><div class="fl" role="cell">{lab}<small>{sub}</small></div>'
            f'<div class="ft" role="cell" aria-hidden="true"><i class="stem {who}" style="left:0;width:{f(v):.2f}%"></i><i class="pt {who}" style="left:{f(v):.2f}%"></i></div>'
            f'<div class="fv" role="cell">{v if v % 1 else f"{v:.1f}"}</div></div>')
    out.append('<div class="fr axis" aria-hidden="true"><div class="fl"></div><div class="ft">'
               + "".join(f'<span style="left:{f(t):.2f}%">{t}</span>' for t in ticks) + '</div><div class="fv"></div></div></div>')
    return "".join(out)


def table(head, rows, cls=""):
    h = "".join(f"<th>{c}</th>" for c in head)
    b = "".join("<tr>" + "".join(f'<td data-h="{head[i]}">{c}</td>' for i, c in enumerate(r)) + "</tr>" for r in rows)
    return f'<div class="tw"><table class="{cls}"><thead><tr>{h}</tr></thead><tbody>{b}</tbody></table></div>'


def pill(kind, text):
    return f'<span class="pill {kind}">{text}</span>'


def ax(i, t):
    return f'<a href="https://arxiv.org/abs/{i}">{t}</a>'


YES, PART, NO, OPEN = (lambda t: pill("good", t)), (lambda t: pill("warn", t)), (lambda t: pill("bad", t)), (lambda t: pill("none", t))

answers = [
    ("Is the world-model approach proven for driving?", NO("Not proven"),
     "It works as a learned representation. It has not beaten a simpler alternative in any matched driving test: with and without the world model, v8F predicts equally good plans. As built, v8F never reads its world model when it plans."),
    ("Is the hierarchy valid?", PART("Partly proven"),
     "Over six training seeds it steers and picks manoeuvres better than a flat model of equal size, most clearly in critical scenes, at night and at intersections. It shows no gain in speed control, distance keeping or on highways, and it has no matched test on a public benchmark."),
    ("How far are we from the original goals?", NO("None met yet"),
     "No closed-loop win, no public benchmark score for v8F, no end-to-end run on Thor. The most promising goal is data efficiency: quality holds down to a quarter of 4,512 clips."),
    ("Does JEPA research support us?", YES("Yes, with a condition"),
     "Published driving models gain from a world model in two ways: it scores or guides each plan while driving, or it is a training signal on far more data than we used. Ours is a training signal on about 25 hours of driving. No paper I found proves hierarchy against a matched flat model in closed-loop driving, so that claim is still open for us to take."),
    ("What decides the next step?", OPEN("One test"),
     "Our best driving model already generates plans worth 97.9 points and picks one worth 91.2. Let the world model do the picking. If it cannot beat a scorer without imagination, the world-model claim leaves the paper."),
]

goals = [
    ("Beat Waymo, Wayve and others with recognised evidence", NO("Not met"),
     "Best score 92.6 PDMS on NAVSIM navtest, from REFe, our flat reproduction of DriveZero. Our best hierarchical model has 85.1. The best published JEPA result has 94.1. v8F has no NAVSIM score at all.",
     "One flagship with one public score"),
    ("Drive in closed loop on Orin or Thor", NO("Not met"),
     "In rendered simulation (48 scenes, 93 starts) v8F lost to its own simple motion baseline at both seeds: it crawls (crawl share +0.41 and +0.40), while steering better. v8F has never run end to end on Thor. After the image encoder it needs 24.4 ms (median) on a pod GPU.",
     "Speed control in simulation, then a Thor run at 100 ms or less"),
    ("About 1,000 times less data", PART("Promising"),
     "With a quarter of the 4,512 clips (the full set is about 25 hours of driving) the loss is not separated from zero. With an eighth it is clearly worse: +0.43 m. There is no comparison yet against another method at equal quality.",
     "A data curve against a published baseline"),
    ("Safety by design", PART("Parts exist"),
     "A machine-checked braking shield never overran the stop point when the true stop was known, but gained nothing with the stop the model itself detects. A distance rule cut unsafe gaps from 12.8 % to 4.9 %, using labelled lead cars.",
     "Vision good enough to feed the shield and the rule; a fallback brain"),
    ("Inference efficiency", PART("Promising"),
     "7.2 million trainable parameters, trained in about 4.4 hours on one small GPU. The frozen encoder dominates the cost.",
     "End-to-end latency on Thor"),
]

concepts = [
    ("H1", "Hierarchy of brains", PART("Partly proven"), "Lateral and tactical gains over six seeds. The strategic level has no contrast of its own yet. The fallback brain is not in v8F."),
    ("H3", "World model with imagination", NO("Not proven"), "Trains well, does not improve driving."),
    ("H4", "Frozen encoder", PART("Works, with a limit"), "Frozen DINOv3 carries position and scene. It does not carry how fast the car ahead is closing in: correlation 0.4 to 0.5, about 0.9 needed."),
    ("H7", "Unlabelled video with inverse dynamics", PART("Half tested"), "The inverse-dynamics loss makes the world model react to steering (0.76 and 0.77 against 0.28 and 0.25 without it). No unlabelled video has been used for v8F."),
    ("H9", "Traffic rules by design", PART("Parts exist"), "Braking shield and distance rule, see above."),
    ("H13", "Extraction heads", YES("Works"), "A supervised lead-car head raised gap reading from R² 0.54 to 0.74."),
    ("H14", "Grounding in physics", YES("Works"), "The plan is a correction on a kinematic motion model. Route checkpoints beat a plain arc by up to 8.8 m at 80 m."),
    ("H5", "Inference tricks from language models", OPEN("Not tested on v8F"), "Only the latency proxy above."),
    ("H6", "Known weak cases of competitors", OPEN("Barely started"), "Night and intersection hold-outs only."),
    ("H2, H8", "Choosing sensors, mixture of experts", OPEN("Not built"), "Design notes exist. Nothing in the v8F code."),
    ("H10, H11", "Learning from experience, self-monitoring", OPEN("Not built"), "Nothing in the v8F code."),
    ("H12", "Language as a side channel", OPEN("Not built in v8F"), "Navigation commands only."),
    ("H15", "Imagining hidden areas", OPEN("Not built"), "Nothing in the v8F code."),
]

wm_for = [
    ("The latent space is healthy and reacts to steering when inverse dynamics is trained with it.", "T0, yaw-rate sensitivity 0.759 and 0.772 against 0.284 and 0.245"),
    ("Keeping a 4×10 grid instead of one average vector keeps the scene: lead gap R² 0.55 and 0.54 against 0.24 and 0.21.", "T0"),
    ("Training on longer imagined rollouts helps speed prediction at 6 s a little.", "T0, +0.035 [+0.009, +0.063], smaller than the seed spread; row 283"),
    ("With a lead-car head, imagined states tell the gap 2 s ahead better than present states do.", "T0, +0.058 [+0.017, +0.108]; row 68. A second model variant did not repeat it"),
    ("A planner that checks imagined gaps reduces unsafe distance.", "T1-kin, −0.035 [−0.058, −0.015]"),
]
wm_against = [
    ("Same model, with and without the world model: no difference in the plans.", "T0, 6 s error −0.071 m [−0.155, +0.010] and +0.030 m [−0.024, +0.085]; failed its bar (H-MINI-WM-1)"),
    ("The world model ranked 117 plans by distance to a goal: about 2 m worse. Even with the true goal it was 1.2 m worse.", "T0; failed (H-V8F-BETA-1)"),
    ("Its states explain nothing about the planner's mistakes.", "T0; row 286"),
    ("The planner that checks imagined gaps is slightly worse than assuming the lead car keeps its speed.", "T1-kin, +0.013 [+0.004, +0.024] over four seeds; row 91"),
    ("A direct audit of 45 readings found none where imagination beat copying the present. 9 were copies, 36 could not be read.", "T0 (H-V8F-IMAG-1)"),
]

forest_m = [
    ("6 s position error, critical scenes", "six seeds", -0.195, -0.340, -0.046),
    ("6 s position error, all scenes", "six seeds", -0.092, -0.199, 0.016),
    ("6 s position error, routine scenes", "six seeds", 0.031, -0.097, 0.161),
    ("Cross-track (sideways) error", "six seeds", -0.165, -0.240, -0.090),
    ("Along-track (forward) error", "six seeds", 0.024, -0.081, 0.137),
]
forest_d = [
    ("All scenes", "six seeds", -1.76, -2.44, -1.19),
    ("Night, trained on day only", "three seeds", -1.755, -2.829, -0.833),
    ("Unseen road types, trained on urban only", "three seeds", -2.689, -5.042, -0.369),
    ("of which intersections", "three seeds", -5.871, -9.266, -2.873),
    ("of which highway", "three seeds", 0.894, -1.034, 3.800),
]

score = [
    ("Logged human driver", "same scoring tool", 94.55, "ref"),
    ("ActWorld-JEPA", "published", 94.1, "pub"),
    ("Drive-JEPA", "published", 93.7, "pub"),
    ("DriveVLA-W0", "published", 93.0, "pub"),
    ("REFe C1", "ours, flat, not adopted", 92.55, "our"),
    ("WA-JEPA", "published", 91.8, "pub"),
    ("Auto-JEPA", "published", 91.3, "pub"),
    ("REFe P6", "ours, flat", 91.2, "our"),
    ("DiffusionDrive", "published, camera and LiDAR", 88.1, "pub"),
    ("refcv10, safety-veto RL", "ours, hierarchical, one training seed", 85.1, "our"),
    ("refcv10 base", "ours, hierarchical", 84.1, "our"),
    ("refcv7", "ours", 70.2, "our"),
]

lit = [
    (ax("2611.16579", "ActWorld-JEPA"), "World model scores 32 candidate plans while driving", "@ACT@", YES("Supports"), "The closest published case for our next test."),
    (ax("2608.20974", "WA-JEPA"), "Video JEPA predicts future and plan together", "@WA@", YES("Supports"), "Future supervision helps, and most of the gain comes from the video-trained encoder."),
    (ax("2607.29031", "Auto-JEPA"), "Frozen V-JEPA 2, one camera, latent intent", "@AUTO@", YES("Supports"), "A frozen JEPA encoder with a compact planner is competitive."),
    (ax("2609.34085", "AD-E2E-JEPA"), "Frozen DINOv3 with the same collapse guard as ours", "Pretraining the projector as a world model lifts imitation from 80.2 to 85.4 EPDMS.", YES("Supports"), "Same ingredients as v8F."),
    (ax("2601.22032", "Drive-JEPA"), "Encoder pretrained on 330 hours of driving video", "With the same simple decoder: V-JEPA 2 86.1, DINOv2 76.1, own video pretraining 89.0 PDMS.", PART("Mixed for us"), "Our own test read the reverse for static scene content: DINOv3 beat V-JEPA 2 on 9 of 9 measures."),
    (ax("2510.12796", "DriveVLA-W0"), "World-model loss at 70,000 to 70 million frames", "Largest gain at 70 million frames: 28.8 % lower position error.", PART("Conditional"), "A world-model loss may simply need more data than we gave it."),
    (ax("2604.03208", "Hierarchical planning with latent world models"), "Hierarchical against flat at equal size, robotics", "Push-T: flat 98 M 35 % and 15 %, hierarchical 94 M 78 % and 61 %.", YES("Supports hierarchy"), "Best matched-size evidence. Not driving."),
    (ax("2610.06805", "H-JEPA"), "Learned levels, the source of our design", "AntMaze: three levels 73 %, two levels 39 %, four levels 63 %. A separate flat model reached 18 %.", YES("Supports hierarchy"), "Three seeds, simulated control, not driving."),
    (ax("2607.15898", "Orbis 2"), "Two-level driving world model against one level at equal size", "Better scene understanding (49.4 against 47.2 mIoU), slower drift, but worse overall video quality (209 against 185, lower is better).", PART("Mixed"), "No closed-loop driving."),
    (ax("2609.03572", "Drive-HWM"), "Slow and fast world model on NAVSIM", "Both 93.8, fast only 93.0, slow only 90.2 PDMS.", PART("Weak support"), "A gain of 0.8, no seeds stated, and the text gives 93.3 where the table gives 93.8."),
    (ax("2607.12547", "Mind the Gap"), "When naive hierarchy fails", "Push-T at long range: naive hierarchy 38.7 %, flat 52.7 %, repaired hierarchy 64.0 %.", PART("Warning"), "Upper levels must only ask for what the lower level can do."),
    (ax("2612.04158", "Plan Where You Land"), "Train on where the model really ends up", "@PWYL@", YES("Supports our finding"), "The same reason our hierarchy needs training on its own driving states."),
    (ax("2612.19224", "Forward Proposals, Backward Anchors"), "Hierarchical search in latent space", "@FOBA@", YES("Supports hierarchy"), "Different checkpoints, not a matched-size test."),
]

missing = [
    ("One flagship.", "v8F has the world model, the typed tactical code and the hierarchy proof. refcv10 and REFe have the public scores. They were never joined, so no single model carries our claims."),
    ("A world model inside the decision.", "Today it is a training loss with weight 0.1. The original plan had four steps: training aid, plan scorer, plan refiner, imagined practice. The scorer was tried once, by goal distance, and failed. The last two were never tried."),
    ("Speed control.", "This is the common failure: crawling in simulation, missed stops, highway speeds outside the training range, no longitudinal gain from the hierarchy. In scenes with a stop, the right stop decision alone cuts the tactical position error by about 1.5 m."),
    ("Motion perception.", "The frozen, pooled image features do not show how fast the lead car closes in. More clips did not improve the gap reading. Fine-tuning the encoder with a distance loss did help between 30 and 60 m in early runs."),
    ("Closed-loop evidence.", "All hierarchy results are rollouts on logged frames. The simulation read was negative."),
    ("Scale.", "Everything is from one size (7.2 M trainable) and at most 14,512 clips. We cannot say how the approach scales."),
    ("Proof standard.", "At least three training seeds, matched controls, and a hierarchy-off control at the final scale. You skipped that control for now, so the hierarchy question on NAVSIM stays undecided."),
]

plan = [
    ("1", "Make the world model pick the plan", "First, decides the claim",
     "REFe P6 generates 64 plans per scene, and the true score of every plan is already stored. The world model imagines the future under each plan, and a small head scores that future for collision, drivable area, time to collision and progress.",
     ["Four controls: the same head without a future, the imagined future with plans swapped, a scorer that only extrapolates motion, and the real future frames as the ceiling.",
      "Why this can work where the first attempt failed: it learns outcomes instead of measuring distance to a goal. Four scorers without a future missed their bar on refcv10, although 10 points of headroom were there."],
     "At least +1.0 PDMS on held-out training logs at two seeds, better than the head without a future, and no safety term worse. Then one navtest read.",
     "The world model enters the flagship and the paper claims it.",
     "If real future frames help and imagined ones do not, train encoder and predictor with the planning loss. If real frames do not help either, the world-model claim leaves the paper until the data ladder in step 4 shows a gain.",
     "Not measured yet. The first step is a timing trial on Thor, capped at 30 minutes, then I bring you the full cost."),
    ("2", "Raise the hierarchical driving score", "In parallel",
     "Keep the live hierarchy and follow the measured losses of refcv10: leaving the drivable area (up to +3.4 to +5.9 points), progress (+2.6), time to collision (+2.0). These ceilings do not add up.",
     ["Seed 1 of the safety-veto training, which you approved. It waits for its Windows check on your PC.",
      "The same training on the hierarchical build, then a predicted goal point at 4 s (ceiling +1.2 to +1.35), then the drivable area."],
     "88.1 first (DiffusionDrive), then 91.2.",
     "The hierarchical line becomes the flagship base.",
     "If two levers in a row miss, move the hierarchy onto REFe's plan generator, which starts 6 points higher. That is an architecture change and your decision.",
     "About 6 GPU-hours per seed for the veto training (measured). About 24 for a full hierarchical run (9,359 steps at 9.2 s)."),
    ("3", "Give the hierarchy speed control", "In parallel",
     "Close the longitudinal gap that every read shows.",
     ["Tactical speed targets relative to current speed, for highways. Another session has this in trial.",
      "A stop detector good enough to feed the shield.",
      "Encoder fine-tuning with distance and closing-speed losses, until the closing-speed correlation reaches 0.9."],
     "Speed and forward error better than the flat model with the interval below zero, three seeds, highway not worse. In simulation, crawl share no worse than the baseline.",
     "The hierarchy claim covers all driving, not only steering.",
     "The paper limits the claim to lateral and tactical driving.",
     "About 4.4 GPU-hours per v8F run at 4,512 clips (measured)."),
    ("4", "Join and scale", "After step 1 or 2 passes",
     "Build one flagship from the winning parts and train it on a ladder of data (1, 3 and 10 times) and size.",
     ["With and without the world model at every rung, because published work says its benefit grows with data.",
      "One matched encoder test, V-JEPA 2 against DINOv3, on planning. The papers and our own test disagree."],
     "Error falls along the ladder with a stated fit range and R². The world-model gain grows or holds.",
     "We can predict what a larger budget buys.",
     "Spend goes to better data and perception instead of size.",
     "The largest cost. Needs a budget from you."),
    ("5", "Prove dominance", "Last",
     "One frozen model, public tests, no tuning on the test set.",
     ["NAVSIM navtest and the harder NAVSIM v2 set.",
      "Closed loop: our 48 rendered scenes and the public HUGSIM benchmark.",
      "Thor end to end, and the data curve against a published baseline.",
      "The hierarchy-off control at this scale. Without it the paper can say the model wins, but not that the hierarchy is the reason."],
     "Above the best published score at that date with its interval, ahead in closed loop, 100 ms or less on Thor, three training seeds, all four metric families.",
     "The dominance claim, stated with its public evidence.",
     "We publish the part that holds: hierarchy or data efficiency.",
     "Set after step 4."),
]


def qa():
    return '<dl class="qa">' + "".join(f'<div><dt>{q}</dt><dd>{p}<p>{t}</p></dd></div>' for q, p, t in answers) + "</dl>"


def ev(items):
    return "<ul class='ev'>" + "".join(f"<li>{a}<small>{b}</small></li>" for a, b in items) + "</ul>"


def steps():
    o = []
    for n, t, when, what, subs, bar, ok, ko, cost in plan:
        o.append(f'<article class="step"><header><span class="n">{n}</span><h3>{t}</h3><span class="when">{when}</span></header><p>{what}</p><ul>'
                 + "".join(f"<li>{s}</li>" for s in subs)
                 + f'</ul><dl><div><dt>Bar</dt><dd>{bar}</dd></div><div><dt>If it passes</dt><dd>{ok}</dd></div><div><dt>If it fails</dt><dd>{ko}</dd></div><div><dt>Cost</dt><dd>{cost}</dd></div></dl></article>')
    return "".join(o)


CSS = """
/* one reading column, tables and interval charts may run wider; road-sign lettering and sign blue as the only accent */
:root{--bg:#f5f7f9;--panel:#ffffff;--ink:#17222c;--mut:#55636f;--line:#d6dde3;--acc:#1b5fae;--our:#257de0;--pub:#f47230;--ref:#7b8792;--good:#0b6b2b;--goodbg:#dff2e4;--warn:#7a4d00;--warnbg:#fbecc9;--bad:#a3211f;--badbg:#fbe0dd;--nonebg:#e6ebef;--head:'Barlow Semi Condensed','Arial Narrow',Arial,sans-serif;--body:'Barlow',Arial,Helvetica,sans-serif}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){--bg:#12181d;--panel:#1a2229;--ink:#e6ecf1;--mut:#9fadb9;--line:#2f3b45;--acc:#7fb6f2;--our:#338ced;--pub:#e76624;--ref:#8b98a4;--good:#8edba4;--goodbg:#173821;--warn:#f0c56a;--warnbg:#43340f;--bad:#f5a39c;--badbg:#4a1f1d;--nonebg:#2a353e;color-scheme:dark}}
:root[data-theme="dark"]{--bg:#12181d;--panel:#1a2229;--ink:#e6ecf1;--mut:#9fadb9;--line:#2f3b45;--acc:#7fb6f2;--our:#338ced;--pub:#e76624;--ref:#8b98a4;--good:#8edba4;--goodbg:#173821;--warn:#f0c56a;--warnbg:#43340f;--bad:#f5a39c;--badbg:#4a1f1d;--nonebg:#2a353e;color-scheme:dark}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:17px/1.55 var(--body)}
main{max-width:1040px;margin:0 auto;padding-block:40px 72px;padding-left:max(16px,env(safe-area-inset-left,0px));padding-right:max(16px,env(safe-area-inset-right,0px));display:grid;gap:56px}
section{display:grid;gap:18px;min-width:0}
p,ul{margin:0;max-width:68ch}
h1,h2,h3{font-family:var(--head);text-wrap:balance;margin:0;line-height:1.15}
h1{font-size:clamp(32px,6vw,46px);font-weight:700}
h2{font-size:28px;font-weight:600}
h3{font-size:21px;font-weight:600}
small{display:block;color:var(--mut);font-size:14px;line-height:1.4}
a{color:var(--acc)}a:focus-visible{outline:2px solid var(--acc);outline-offset:2px}
.lede{font-size:19px;color:var(--mut)}
.top{display:grid;gap:12px;border-bottom:3px solid var(--acc);padding-bottom:24px}
.pill{display:inline-block;font:600 14px/1.3 var(--head);letter-spacing:.02em;padding:3px 9px;border-radius:4px;white-space:nowrap}
.good{background:var(--goodbg);color:var(--good)}.warn{background:var(--warnbg);color:var(--warn)}.bad{background:var(--badbg);color:var(--bad)}.none{background:var(--nonebg);color:var(--ink)}
.qa{margin:0;display:grid;border-top:1px solid var(--line)}
.qa>div{display:grid;grid-template-columns:minmax(0,5fr) minmax(0,9fr);gap:8px 28px;padding:18px 0;border-bottom:1px solid var(--line)}
.qa dt{font:600 20px/1.25 var(--head)}.qa dd{margin:0;display:grid;gap:8px;justify-items:start}
.tw{overflow-x:auto;min-width:0}
table{border-collapse:collapse;width:100%;font-size:16px;line-height:1.45}
th{text-align:left;font:600 14px/1.3 var(--head);letter-spacing:.03em;color:var(--mut);padding:8px 14px 8px 0;border-bottom:2px solid var(--line)}
td{vertical-align:top;padding:12px 14px 12px 0;border-bottom:1px solid var(--line)}
td:first-child{font-weight:600}
.cols{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:28px}
.cols>div{display:grid;gap:12px;align-content:start;border-top:3px solid var(--line);padding-top:14px}
.ev{list-style:none;padding:0;display:grid;gap:14px}
.note{border-left:3px solid var(--acc);padding:4px 0 4px 16px}
.forest{display:grid;gap:2px;background:var(--panel);border:1px solid var(--line);border-radius:6px;padding:16px 18px 10px}
.fr{display:grid;grid-template-columns:minmax(0,250px) minmax(0,1fr) minmax(0,190px);gap:18px;align-items:center;min-height:46px}
.dots .fr{grid-template-columns:minmax(0,250px) minmax(0,1fr) 56px;min-height:42px}
.fl{font-size:16px;line-height:1.3}.fv{font-variant-numeric:tabular-nums;font-size:15px;line-height:1.3}
.ft{position:relative;height:24px}
.ft i{position:absolute;display:block}
.zero{top:-12px;bottom:-12px;width:1px;background:var(--mut)}
.ci{top:11px;height:2px}.ci.sep{background:var(--our)}.ci.ns{background:var(--ref)}
.pt{top:6px;width:12px;height:12px;margin-left:-6px;border-radius:50%;box-shadow:0 0 0 2px var(--panel)}
.pt.sep,.pt.our{background:var(--our)}.pt.ns{background:var(--panel);border:2px solid var(--ref)}.pt.pub{background:var(--pub)}.pt.ref{background:var(--ref)}
.stem{top:11px;height:2px;background:var(--line)}
.axis{min-height:26px}.axis span{position:absolute;top:0;transform:translateX(-50%);font-size:13px;color:var(--mut);font-variant-numeric:tabular-nums}
.key{display:flex;flex-wrap:wrap;gap:6px 20px;font-size:15px;color:var(--mut)}
.key b{display:inline-block;width:11px;height:11px;border-radius:50%;margin-right:7px}
.miss{padding-left:22px;display:grid;gap:12px}
.step{display:grid;gap:12px;background:var(--panel);border:1px solid var(--line);border-radius:6px;padding:20px}
.step header{display:flex;flex-wrap:wrap;gap:6px 14px;align-items:baseline}
.step .n{font:700 24px/1 var(--head);color:var(--acc)}.step .when{color:var(--mut);font-size:15px}
.step ul{padding-left:20px;display:grid;gap:6px}
.step dl{margin:4px 0 0;display:grid;gap:8px;border-top:1px solid var(--line);padding-top:12px}
.step dl>div{display:grid;grid-template-columns:110px minmax(0,1fr);gap:12px}.step dt{font:600 16px/1.5 var(--head);color:var(--mut)}.step dd{margin:0;max-width:66ch}
.terms{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,230px),1fr));gap:14px 28px;margin:0}
.terms dt{font:600 17px/1.3 var(--head)}.terms dd{margin:0;color:var(--mut);font-size:15px;line-height:1.45}
@media (max-width:720px){.qa>div,.cols{grid-template-columns:minmax(0,1fr)}.fr{grid-template-columns:minmax(0,1fr);gap:4px;padding:10px 0;border-bottom:1px solid var(--line)}.dots .fr{grid-template-columns:minmax(0,1fr) 52px}.dots .ft{grid-column:1/-1;grid-row:2}.zero{top:0;bottom:0}.axis{border:0}.fr small{display:inline;margin-left:8px}
table,tbody,tr,td{display:block}thead{display:none}tr{padding:14px 0;border-bottom:1px solid var(--line)}td{border:0;padding:3px 0}.step dl>div{grid-template-columns:minmax(0,1fr);gap:0}}
"""


def page():
    lit_rows = [(a, b, c, d + f"<small>{e}</small>") for a, b, c, d, e in lit]
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>v8F flagship review</title>
<meta name="claude:search" content="A research review of the v8F autonomous-driving model: verdicts on its world model and its hierarchy, distance to the original goals, comparison with JEPA papers, and a five-step plan. Read top to bottom: answers first, then tables, interval charts and the plan. A technical progress report.">
<meta name="claude:viewport-fit-sides" content="cover">
<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Barlow+Semi+Condensed:wght@600;700&family=Barlow:wght@400;600&display=swap">
<style>{CSS}</style></head><body><main>
<header class="top"><h1>v8F flagship review</h1>
<p class="lede">Where we stand against the original goals, what is proven, and the plan to prove the rest. 23 December 2026.</p></header>

<section><h2>The answers</h2>{qa()}</section>

<section><h2>Distance to the original goals</h2>
{table(["Goal", "State", "Where we are", "What is missing"], goals)}</section>

<section><h2>Is the world model proven?</h2>
<p>No. It learns something useful, but so far the driving is not better because of it.</p>
<div class="cols"><div><h3>What speaks for it</h3>{ev(wm_for)}</div><div><h3>What speaks against it</h3>{ev(wm_against)}</div></div>
<p class="note">The main reason is design, not a law of nature. The plan comes from three heads that never look at the imagined future. The one time the world model chose plans, it compared them by distance to a goal, and closeness in latent space is not the same as good driving. The useful form, a world model that predicts the outcome of each plan, has not been tried here.</p></section>

<section><h2>Is the hierarchy proven?</h2>
<p>Partly. The charts show hierarchical minus flat, same size, same data, both trained on their own driving states. Left of zero means the hierarchy is better. Bars are 95 % intervals.</p>
<h3>Position errors, in metres</h3>
{forest(forest_m, -0.4, 0.2, [-0.4, -0.2, 0, 0.2], 3, "m")}
<h3>Heading error, in degrees</h3>
{forest(forest_d, -10, 5, [-10, -5, 0, 5], 2, "degrees")}
<div class="key"><span><b style="background:var(--our)"></b>interval excludes zero</span><span><b style="background:transparent;border:2px solid var(--ref)"></b>could be zero</span></div>
<small>Measured, T1-kin (own-action rollout on logged frames), 2,399 windows from 141 clips, clips and seeds resampled together. Register rows H-V8F-PROOF-287, 289 and 290.</small>
<ul class="miss">
<li><strong>What holds:</strong> steering, yaw rate (−4.8°/s) and joint manoeuvre choice (error rate −0.104), at night and at intersections it never trained on.</li>
<li><strong>What does not:</strong> speed (−0.087 m/s [−0.219, +0.044]), distance keeping (equal), and highways.</li>
<li><strong>Condition:</strong> the advantage appears only after training on the model's own driving states. Before that, the flat model is better on speed.</li>
<li><strong>Strategic level:</strong> not separately tested. The two models differ only in what the lowest level reads.</li>
<li><strong>On NAVSIM:</strong> the driving score falls by about 21 points when the tactical signals are shuffled, so the model relies on them. That shows use, not benefit. The first full hierarchical build scored 0.3 below its parent model, and the matched test was skipped, so the question is undecided.</li>
<li><strong>One fix to our paper:</strong> version 12 still says the hierarchy dominates over all scenes. A flaw in the interval calculation was found afterwards, and that overall result is no longer separated. The critical-scene result stands.</li></ul></section>

<section><h2>Where the driving score stands</h2>
<p>NAVSIM navtest, PDMS out of 100. This is an open-loop benchmark: the other cars do not react. v8F is not on it because it has never been run there.</p>
{dots(score, 60, 100, [60, 70, 80, 90, 100])}
<div class="key"><span><b style="background:var(--our)"></b>ours</span><span><b style="background:var(--pub)"></b>published</span><span><b style="background:var(--ref)"></b>human reference</span></div>
<p class="note">REFe P6 picks a plan worth 91.2 on average, while the best of its 64 plans is worth 97.9. The gap is 6.7 points [6.1, 7.3]. Of its 384 zero-score picks, 355 had a usable plan in the same set. Choosing well has a higher ceiling than any other lever we have measured.</p></section>

<section><h2>What the JEPA literature says</h2>
{table(["Work", "What it does", "Result", "For us"], lit_rows)}
<p>Two patterns stand out. A world model helps driving when it scores or guides each plan (ActWorld-JEPA, {ax("2609.26299", "ForeDrive")}), or as a training signal when there is far more data (DriveVLA-W0). v8F does neither yet. And hierarchy wins on long tasks in robotics, but only when the upper level asks for things the lower level can reach.</p></section>

<section><h2>The frontier concepts, one by one</h2>
{table(["Nr", "Concept", "State in v8F", "Evidence"], concepts)}</section>

<section><h2>What is missing to scale and win</h2><ol class="miss">{"".join(f"<li><strong>{a}</strong> {b}</li>" for a, b in missing)}</ol></section>

<section><h2>The plan</h2>
<p>Ordered by what each step can decide. Your power pause stands: every GPU step below waits for its own yes. The hierarchy stays in every driving model.</p>
{steps()}</section>

<section><h2>How to read the numbers</h2>
<dl class="terms"><div><dt>T0</dt><dd>Prediction from logged states. Says what the model knows, not how it drives.</dd></div>
<div><dt>T1-kin</dt><dd>The model follows its own actions with a simple motion model, on logged camera frames. Still not real driving.</dd></div>
<div><dt>NAVSIM PDMS, EPDMS</dt><dd>Public scores from 0 to 100 for collision, drivable area, time to collision, progress and comfort. EPDMS is version 2 and not comparable with PDMS.</dd></div>
<div><dt>Rendered simulation (T2)</dt><dd>The camera image follows the car's own movement. The only level here that counts as driving.</dd></div>
<div><dt>Separated</dt><dd>The 95 % interval excludes zero. With one training seed this is necessary but not enough.</dd></div>
<div><dt>Published values</dt><dd>Read from the papers. Their setups differ from ours in sensors and data.</dd></div></dl>
<small>Our numbers come from the claims register and the model registry at commit 4ff8cc83. Simulation: D-V8F-T2-DOM-1. Selection gap: D-P6-SELQ-1. World-model ablation: H-MINI-WM-1. Loss analysis: D-PDMS-ATTR-1. Safety-veto training: D-R10RL-VETO-NAVTEST-1. Data efficiency: paper version 12, data-efficiency section.</small></section>
</main></body></html>"""


if __name__ == "__main__":
    html = page()
    fills = {}
    for a in sys.argv[2:]:
        k, v = a.split("=", 1)
        fills[k] = v
    for k, v in fills.items():
        html = html.replace(f"@{k}@", v)
    open(sys.argv[1], "w", encoding="utf-8", newline="\n").write(html)
    print(len(html), "chars; unfilled:", [k for k in ("ACT", "WA", "AUTO", "PWYL", "FOBA") if f"@{k}@" in html])
