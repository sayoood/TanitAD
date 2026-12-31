"""MM 2026-12-03 ORACLE-CEILING DIAGNOSTIC on navtest (reported, not deciding; no deployable arm is read, so the K ledger does not move).
How much navtest T1 PDMS would the agent veto buy with PERFECT perception?  Same checker, same MF-T bits machinery as vagt_check_run.run_bits;
label-side arms only (GT agents by the pickle route on the scorer's frame sequence, D13), all flagged control=True (run_bits then needs no CALIB):
  VA-GT0        gt0 agents, the scorer-aligned true future (gt_sc), map-free, BEV clip      = VAGT's VA-GT0 arm, on navtest
  A0            gt0 agents, cv_heading (true box + true speed, constant velocity), map-free  = VAGT's A0 arm, on navtest
  GT-STATIC     gt0 agents with vel := (0, 0), cv_heading, map-free                       (what a velocity-collapsed head reports, with perfect boxes)
Reported per arm under agg32 and pdac*p_ep: the paired log-cluster CI of the PDMS delta vs C1's pick (x100), every sub-score, switches, recoveries.
usage: diag_ceiling_nt.py bits <out_dir> <shard i/n> [limit] | diag_ceiling_nt.py read <out_dir> <out_json>"""
import json
import sys

import numpy as np

sys.path.insert(0, 'E:/Projects/TanitAD-artifacts/vagt/read')
import vagt_check_run as V  # noqa: E402

SPEC = {'set': 'navtest', 'phase': 'DIAG-ceiling', 'note': 'MM oracle-ceiling diagnostic 2026-12-03, reported not deciding, label-side arms only',
        'arms': [{'name': 'VA-GT0', 'src': 'gt0', 'mode': 'gt_sc', 'mapfree': True, 'bev': True, 'control': True},
                 {'name': 'A0', 'src': 'gt0', 'mode': 'cv_heading', 'mapfree': True, 'bev': False, 'control': True},
                 {'name': 'GT-STATIC', 'src': 'gt0_static', 'mode': 'cv_heading', 'mapfree': True, 'bev': False, 'control': True}]}

_orig = V.arm_agents


def arm_agents(arm, token, log, heads, labels):
    if arm['src'] == 'gt0_static':
        return [dict(a, vel=(0.0, 0.0)) for a in labels.agents(log, token)]
    return _orig(arm, token, log, heads, labels)


V.arm_agents = arm_agents


def cmd_bits(out, shard, limit=0):
    V.run_bits('navtest', SPEC, out, shard=shard, limit=int(limit))


def cmd_read(out, out_json, allow_partial='0'):
    b = V.load_bits(out, allow_partial=allow_partial == '1')
    c1 = V.load_navtest(b['tokens'])
    B = V.Boot(c1.logs)
    res = {'tool': 'diag_ceiling_nt/1', 'tier': 'T1 (navtest harness-exact tracked table)', 'tokens': c1.N, 'logs': B.L,
           'c1_ship_pdms_x100': float(c1.pd_ship.mean() * 100), 'estimator': 'paired log-cluster bootstrap (vagt_check_run.Boot)',
           'status': 'ORACLE CEILING (perfect perception), reported not deciding; not a lever claim', 'arms': {}}
    for name in [a['name'] for a in SPEC['arms']]:
        ok = V.survive(b['nc'][name], b['ttc'][name])
        for rk in ('agg32', 'pdac*p_ep'):
            ev = V.arm_eval(c1, ok, rk, B)
            res['arms'][f'{name}|{rk}'] = {k: v for k, v in ev.items() if not k.startswith('_')}
    json.dump(res, open(out_json, 'w'), indent=1, default=float)
    print('tokens', c1.N, 'C1 ship pdms x100', round(res['c1_ship_pdms_x100'], 4))
    for k, v in res['arms'].items():
        print(k, 'pdms', {kk: round(vv, 4) for kk, vv in v['pdms'].items()}, 'sw', v['n_switched'], 'rec', v['n_recoveries'], 'false', v['n_false_moves'])


if __name__ == '__main__':
    if sys.argv[1] == 'bits':
        cmd_bits(*sys.argv[2:])
    elif sys.argv[1] == 'read':
        cmd_read(*sys.argv[2:])
    else:
        raise SystemExit(__doc__)
