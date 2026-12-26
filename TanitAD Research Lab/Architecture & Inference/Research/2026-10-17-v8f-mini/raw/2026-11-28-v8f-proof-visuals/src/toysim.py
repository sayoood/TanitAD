"""toysim.py -- an ILLUSTRATION with made-up numbers (not data): the rule of dist_rule.py (cap + braking floor, lag form, constant-speed lead forecast)
applied to an ego that wants to keep its speed, behind a lead that starts braking. Compares a check every `every` steps.
Constants D, TAU, B_MAX equal dist_rule.py (3.0 m, 1.2 s, 6.0 m/s2); dt = 0.2 s."""
import numpy as np

DT, D, TAU, BMAX, N = 0.2, 3.0, 1.2, 6.0, 30


def project(g0, v_L, v0, v_wish):
    """One projection over N steps: plan wants to keep v_wish; returns the new arc lengths a'(1..N) (the card form with the floor limiting the cap)."""
    a_prev, v_prev, lag, out = 0.0, v0, 0.0, []
    for i in range(1, N + 1):
        a_w = v_wish * DT * i - lag
        a_c = g0 + v_L * DT * i - max(D, TAU * v_prev)
        a_f = a_prev + max(0.0, v_prev - BMAX * DT) * DT
        a_i = min(a_w, max(a_f, a_c))          # cap-only form: the floor limits how hard the cap slows, never lifts
        lag = v_wish * DT * i - a_i
        v_prev = (a_i - a_prev) / DT
        a_prev = a_i
        out.append(a_i)
    return np.array(out)


def run(every, steps=45, gap0=24.0, v_own=14.0, v_lead0=14.0, brake_step=6, brake=-4.0, v_lead_min=3.0, v_wish=14.0):
    """returns dict of arrays over steps 0..steps: ego_x, lead_x (rear of lead measured from ego front at 0), gap, v_ego, v_lead, checks"""
    ex = [0.0]; lx = [gap0]; ve = [v_own]; vl = [v_lead0]; checks = []
    plan = None; plan_start = 0; base_x = 0.0
    for n in range(steps):
        if n % every == 0:
            g0 = lx[n] - ex[n]
            plan = project(g0, vl[n], ve[n], v_wish); plan_start = n; base_x = ex[n]; checks.append(n)
        k = n - plan_start                       # index of the step to execute from the plan
        a_prev = plan[k - 1] if k > 0 else 0.0
        v_new = (plan[k] - a_prev) / DT
        ex.append(ex[n] + v_new * DT); ve.append(v_new)
        v_l = vl[n]
        if n >= brake_step:
            v_l = max(v_lead_min, v_l + brake * DT)
        vl.append(v_l); lx.append(lx[n] + v_l * DT)
    ex, lx = np.array(ex), np.array(lx)
    return dict(ego_x=ex, lead_x=lx, gap=lx - ex, v_ego=np.array(ve), v_lead=np.array(vl), checks=checks)


if __name__ == "__main__":
    for e in (5, 1):
        r = run(e)
        print(e, "min gap %.2f at step %d" % (r["gap"].min(), r["gap"].argmin()), "gap@end %.1f" % r["gap"][-1])
        print(np.round(r["gap"][::3], 1))
