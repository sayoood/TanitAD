"""MM 2026-12-03 DIAGNOSTIC (reported, not deciding; no card bar reads it): rank VELOCITY vs BOX quality as the cause of VAGT's HC40 CAL-NULL.
Same checker, same HC40 tokens, same MF-T bits machinery as vagt_check_run.run_bits; four map-free arms:
  DX-A0             gt0 agents, cv_heading                         IDENTITY CONTROL: must equal the banked A0-HC40 bits exactly
  DX-GT-STATIC      gt0 agents with vel := (0, 0), cv_heading      perfect boxes, frozen agents (what a collapsed velocity head reports)
  DX-HEAD-CV@0.90   head s0 agents at tau*_0 = 0.9, cv_vel         the head's own velocity, CV (VA used 'fut'; reported beside it)
  DX-HEAD-GTV@0.90  the same head agents, each one matched (greedy by distance, one-to-one, <= 2 m) to a gt0 agent takes that agent's
                    velocity; unmatched head agents keep their own; cv_vel        head boxes + true velocity
Reading: DX-GT-STATIC near VA and DX-HEAD-GTV near A0 => velocity is the lever (temporal input); DX-HEAD-GTV still far below A0 => boxes/presence too.
usage: diag_velrank.py bits <out_dir> <shard i/n> [limit] | diag_velrank.py read <out_dir> <banked_bits_dir> <out_json>"""
import json
import sys

import numpy as np

sys.path.insert(0, 'E:/Projects/TanitAD-artifacts/vagt/read')
import vagt_check_run as V  # noqa: E402

HEAD = 'F:/vagt_run/dumps/hc40__s0.npz'
TAU = 0.9
SPEC = {'set': 'hc40', 'phase': 'DIAG-velrank', 'note': 'MM diagnostic 2026-12-03, reported not deciding',
        'arms': [{'name': 'DX-A0', 'src': 'gt0', 'mode': 'cv_heading', 'mapfree': True, 'bev': False},
                 {'name': 'DX-GT-STATIC', 'src': 'gt0_static', 'mode': 'cv_heading', 'mapfree': True, 'bev': False},
                 {'name': 'DX-HEAD-CV@0.90', 'src': 'head', 'head': HEAD, 'tau': TAU, 'mode': 'cv_vel', 'mapfree': True},
                 {'name': 'DX-HEAD-GTV@0.90', 'src': 'head_gtvel', 'head': HEAD, 'tau': TAU, 'mode': 'cv_vel', 'mapfree': True}]}

_orig = V.arm_agents


def gtvel(head_ag, gt_ag, r=2.0):
    pairs = sorted(((float(np.hypot(h['box'][0] - g['box'][0], h['box'][1] - g['box'][1])), i, j)
                    for i, h in enumerate(head_ag) for j, g in enumerate(gt_ag)), key=lambda x: x[0])
    used_h, used_g, out = set(), set(), [dict(a) for a in head_ag]
    for d, i, j in pairs:
        if d > r:
            break
        if i in used_h or j in used_g:
            continue
        used_h.add(i); used_g.add(j)
        out[i]['vel'] = tuple(gt_ag[j]['vel'])
    return out


def arm_agents(arm, token, log, heads, labels):
    if arm['src'] == 'gt0_static':
        return [dict(a, vel=(0.0, 0.0)) for a in labels.agents(log, token)]
    if arm['src'] == 'head_gtvel':
        return gtvel(heads[arm['head']].agents(token, arm['tau']), labels.agents(log, token))
    return _orig(arm, token, log, heads, labels)


V.arm_agents = arm_agents


def cmd_bits(out, shard, limit=0):
    # run_bits loads heads only for src == 'head' arms; DX-HEAD-CV carries the same path, so heads[HEAD] exists for head_gtvel too
    V.run_bits('hc40', SPEC, out, shard=shard, limit=int(limit))


def cmd_read(out, banked, out_json):
    b = V.load_bits(out)
    bb = V.load_bits(banked)
    c1 = V.load_hc40().subset(b['tokens'])
    pos = {t: i for i, t in enumerate(bb['tokens'])}
    ix = np.array([pos[t] for t in b['tokens']])
    ident = bool(np.array_equal(b['nc']['DX-A0'], bb['nc']['A0-HC40'][ix]) and np.array_equal(b['ttc']['DX-A0'], bb['ttc']['A0-HC40'][ix]))
    B = V.Boot(c1.logs)
    res = {'tool': 'diag_velrank/1', 'tier': 'T1 (HC40 tracked table; likely IN-SAMPLE for C1, D9)', 'tokens': c1.N, 'ranking': 'agg32',
           'estimator': 'paired log-cluster bootstrap (vagt_check_run.Boot)', 'CTRL_identity_DX-A0_eq_banked_A0-HC40': ident, 'arms': {}}
    for name in [a['name'] for a in SPEC['arms']]:
        ev = V.arm_eval(c1, V.survive(b['nc'][name], b['ttc'][name]), 'agg32', B)
        res['arms'][name] = {k: v for k, v in ev.items() if not k.startswith('_')}
    for name in ('VA-GT0', 'A0-HC40', 'HA-s0@0.90'):
        ev = V.arm_eval(c1, V.survive(bb['nc'][name][ix], bb['ttc'][name][ix]), 'agg32', B)
        res['arms']['banked:' + name] = {k: v for k, v in ev.items() if not k.startswith('_')}
    json.dump(res, open(out_json, 'w'), indent=1, default=float)
    for k, v in res['arms'].items():
        print(k, 'pdms x100', v['pdms'], 'switched', v['n_switched'], 'better', v['n_switched_better'], 'worse', v['n_switched_worse'])
    print('identity control', ident)


if __name__ == '__main__':
    if sys.argv[1] == 'bits':
        cmd_bits(*sys.argv[2:])
    elif sys.argv[1] == 'read':
        cmd_read(*sys.argv[2:])
    else:
        raise SystemExit(__doc__)
