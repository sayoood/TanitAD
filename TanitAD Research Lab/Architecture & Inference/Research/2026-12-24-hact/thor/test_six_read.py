"""test_six_read.py FOLDER : six_read.py on made-up files whose answers are known. Each mark once passing and once failing, a shuffled token order, a missing recording and wrong twins refused, a fault planted in the
AP and in the interval. Writes only into FOLDER (removed file by file at the end)."""
import contextlib, io, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import six_read as SR

D = sys.argv[1]
os.makedirs(D, exist_ok=True)
N, NR, K, NE = 240, 12, 4, 48
g = np.random.default_rng(5)
CHECKS = []


def check(name, ok):
    CHECKS.append(bool(ok))
    print(("ok   " if ok else "FAIL ") + name)


def save(name, **a):
    p = os.path.join(D, name)
    np.savez(p, **a)
    return p


# ------------------------------------------------------------------------------------------------ the made-up world
tok = np.array([f"t{i:04d}" for i in range(N)])
log = np.array([f"rec{i % NR:02d}" for i in range(N)])
terms = np.ones((N, K, 5))
terms[:, 0, 4] = 0.2                       # plan 0, the planner's favourite: 66.67 points
terms[:, 2, 0] = 0.0                       # plan 2: a collision, 0 points
terms[:, 3, 4] = 0.7                       # plan 3: 87.5 points
key = np.tile(np.array([3.0, 0.0, -1.0, -2.0]), (N, 1))
fan = np.zeros((N, K, 8, 2))
fan[..., 0] = np.array([0.5, 1, 1.5, 2, 3, 4, 5, 6]) * 5
log_xy = np.zeros((N, 12, 2))
log_xy[..., 0] = np.arange(1, 13) * 0.5 * 5 + g.normal(0, 0.5, (N, 1))
log_xy[..., 1] = g.normal(0, 1.0, (N, 1))
v0 = g.uniform(3, 10, N)
box = np.zeros((N, 6, 11, 5), np.float32)
box[..., :2] = g.uniform(-10, 25, (N, 6, 1, 2))
box_ok = np.ones((N, 6, 11), bool)
pack = dict(token=tok, log=log, key=key, terms=terms, ddc=np.ones((N, K)), off_cmd=np.zeros((N, K)), cmd=np.where(np.arange(N) % 5 == 0, 0, 1), v0=v0, a0=np.zeros(N), yr=np.zeros(N), fan=fan, log_xy=log_xy, log_ok=np.ones((N, 12), bool),
            box=box, box_ok=box_ok, kind=np.tile(np.array([0, 0, 1, 1, 2, 0], np.int8), (N, 1)), t_fail=np.full((N, K, 4), 20))
P = save("pack.npz", **pack)
around = save("around.npz", token=tok, rear_box=np.full((N, 3, 11, 5), -20, np.float16), rear_ok=np.ones((N, 3, 11), bool), rear_kind=np.zeros((N, 3), np.int8))

xs, ys = np.arange(-31, 34, 4.0), np.arange(-26, 27, 4.0)
cell = np.stack(np.meshgrid(xs, ys, indexing="ij"), -1)
NX, NY = cell.shape[:2]
true = g.random((N, 3, NX, NY)) < 0.05
true2 = (np.roll(true, 1, 2) & (g.random((N, 3, NX, NY)) < 0.6)) | (g.random((N, 3, NX, NY)) < 0.02)
side = (np.abs(np.degrees(np.arctan2(cell[..., 1], cell[..., 0]))) > 60)


def logits(t, strength, noise):
    return (strength * t + noise * g.normal(0, 1, t.shape)).astype(np.float16)


def scores(picks):
    s = g.normal(0, 0.01, (N, K)).astype(np.float32)
    s[np.arange(N), picks] += 5
    return s


GOOD = np.ones(N, int)


def with_(rows, plan):
    p = GOOD.copy()
    p[rows] = plan
    return p


def maps_file(name, picks, now=None, later=None):
    now = logits(true, 4, 1) if now is None else now
    later = logits(true2, 6, 0.8) if later is None else later
    return save(name, token=tok, log=log, six_score=scores(picks), six_occ_now=now, six_occ_2s=later, six_seen=np.ones((N, NX, NY), bool), true_occ_now=true, true_occ_2s=true2, true_there_now=np.ones(N, bool),
                true_there_2s=np.ones(N, bool), cell_xy=cell, rows_behind=np.array(8), hide=np.array("none"))


def sets_file(name, **change):
    out = {n + "_score": scores(change.get(n, GOOD)) for n in (*SR.MARK3, *SR.NO)}
    return save(name, token=tok, log=log, hide=np.array("none"), **out)


def res_of(picks):
    r = np.zeros((N, K, 3))
    r[np.arange(N), picks, 0] = 100
    return r


twin = save("twin.npz", token=tok, res=res_of(GOOD))
echo = np.zeros((N, 8, 2), np.float32)
echo[..., 0] = np.array([0.5, 1, 1.5, 2, 3, 4, 5, 6]) * 5
save("echo.npz", token=tok, echo=echo, keep=echo)
I = np.arange(NE)
J = I + 100 + (np.arange(NE) % NR == (np.arange(NE) + 100) % NR)
assert (log[I] != log[J]).all()
TW = os.path.join(D, "twins")
os.makedirs(TW, exist_ok=True)
np.savez(os.path.join(TW, "run0.npz"), I=I, J=J)


def ego_file(name, follow=0.3, ayr_picks=None, as_is=None, J_=J, twin_weight=0.8):
    pk = [GOOD[I] if as_is is None else as_is[I], with_(np.arange(0, NE, 2), 2)[I], GOOD[I] if ayr_picks is None else ayr_picks[I], GOOD[I], GOOD[I]]
    goal = np.zeros((NE, 3, 4), np.float32)
    dh, dj = log_xy[I, 7] - echo[I, 5], log_xy[J_, 7] - echo[J_, 5]
    goal[:, 1, :2] = echo[I, 5] + 0.7 * dh
    gl = [goal.copy() for _ in range(5)]
    gl[1][:, 1, :2] = echo[I, 5] + twin_weight * dj
    gl[3][:, 1, 0] += follow * 0.2 * v0[I] * 4
    gl[4][:, 1, 0] += follow * -0.2 * v0[I] * 4
    return save(name, I=I, J=J_, token=tok[I], twin_token=tok[J_], **{f"pick{c}": pk[c] for c in range(5)}, **{f"goal{c}": gl[c] for c in range(5)})


good = dict(six=maps_file("six.npz", GOOD), sets=sets_file("sets.npz", **{n: with_([], 0) for n in ()}), ego=ego_file("ego.npz"))


def judge(tag, **change):
    f = {**good, **change}
    out = os.path.join(D, "out_" + tag)
    argv = ["judge", "--pack", P, "--around", around, "--six", f["six"], "--sets", f["sets"], "--ego", f["ego"], "--twin", twin, "--twin-look", "none", "--echo", os.path.join(D, "echo.npz"), "--twins", TW,
            "--far", "none", "--levels-d", "none", "--scenes", str(N), "--recordings", str(NR), "--ego-scenes", str(NE), "--out", out]
    with contextlib.redirect_stdout(io.StringIO()):
        SR.main(argv)
    text = open(os.path.join(out, "READ_SIX_Vf0.txt")).read()
    return json.load(open(os.path.join(out, "READ_SIX_Vf0.json"))), text


def refused(tag, word, **change):
    try:
        judge(tag, **change)
    except SystemExit as e:
        check(f"{tag}: refused with {word} ({str(e)[:90]})", word in str(e))
        return
    check(f"{tag}: refused with {word}", False)


def marks(o):
    return "".join("P" if o["verdict"][k] else "F" for k in "12345")


# ------------------------------------------------------------------------------------------------ all pass
o, text = judge("all_pass")
last = text.strip().split("\n")[-1]
check(f"all five pass: {marks(o)}", marks(o) == "PPPPP")
check("last line: " + last, last == "ZZSIXREAD 1:pass 2:pass 3:pass 4:pass 5:pass | SIX CAMERAS WORK: YES | DOES NOT LEAN ON THE DRIVER'S ACTION: YES | ADOPT: YES")
check("mark 1 difference is exactly 0 and nothing is separated worse", o["rows"]["six"]["PDMS"]["minus_twin"] == [0.0, 0.0, 0.0] and not o["separated_worse"])
check("mark 3 loses 0 and mark 4 stands 33.33 above the planner", abs(o["cameras"]["four"]["six_minus_it"][0]) < 1e-9 and abs(o["cameras"]["no_F0"]["minus_planner"][0] - 100 / 3) < 1e-6)
check("mark 2: cells and road users of the bands stand in the txt", "cells with a road user / cells" in text and "road users of now per band" in text)
w = o["drives_by_the_picture"]["exchange_of_pictures_weights"]["ahead"]
check(f"mark 5 beside: the goal's weight on the picture's driver reads the planted 0.8 ({w[chr(112) + 'icture of a twin: the PICTURE' + chr(39) + 's driver'][0]})", abs(w["picture of a twin: the PICTURE's driver"][0] - 0.8) < 0.01)
check(f"mark 5 beside: a false speed followed by the planted 0.3 ({o['drives_by_the_picture']['false_speed']['speed +20 %']['goal_4s_follows'][0]})", abs(o["drives_by_the_picture"]["false_speed"]["speed +20 %"]["goal_4s_follows"][0] - 0.3) < 0.01)

# ------------------------------------------------------------------------------------------------ mark 1
o, text = judge("m1_cost", six=maps_file("six_1a.npz", with_(np.arange(NR), 2)))          # one collision in every recording
q = o["rows"]["six"]
check(f"mark 1 fails on the score ({q['PDMS']['minus_twin'][0]:.2f}), collisions separated worse, rows printed", not o["verdict"]["1"] and q["NC"]["separated_worse"] and "six cameras" in "\n".join(o["separated_worse"]))
# small cost, no collision: -0.21 by EP alone (plan 3 costs 12.5 points in 4 of 240 scenes)
o, _ = judge("m1_small", six=maps_file("six_1b.npz", with_([0, 1, 2, 3], 3)))
d = o["rows"]["six"]["PDMS"]["minus_twin"]
check(f"mark 1 fails at a mean under -0.2 ({d[0]:.3f}) though no collision is worse", not o["verdict"]["1"] and d[0] < -0.2 and not o["rows"]["six"]["NC"]["separated_worse"])
o, _ = judge("m1_edge", six=maps_file("six_1c.npz", with_([0, 1], 3)))
check(f"mark 1 passes at {o['rows']['six']['PDMS']['minus_twin'][0]:.3f}", o["verdict"]["1"])

# ------------------------------------------------------------------------------------------------ mark 2
o, _ = judge("m2_blind_side", six=maps_file("six_2a.npz", GOOD, now=np.where(side, logits(true, 0.3, 1), logits(true, 4, 1)).astype(np.float16)))
r = o["sees_around"]["built"]
check(f"mark 2 fails when the side is nearly blind: share {r['ratio'][0]:.2f}, gain {r['gain'][0]:+.3f}", not o["verdict"]["2"] and not r["passes_ratio"] and r["passes_gain"])
o, _ = judge("m2_still", six=maps_file("six_2b.npz", GOOD, later=logits(true2, 0.0, 1)))
r = o["sees_around"]["built"]
check(f"mark 2 fails when the 2 s map is noise: share {r['ratio'][0]:.2f}, gain {r['gain'][0]:+.3f}", not o["verdict"]["2"] and r["passes_ratio"] and not r["passes_gain"])


# the AP itself against a plain sum over thresholds, with ties and with repeated recordings; then the same with a planted fault
def plain_ap(score, label, weight):
    total, ap, seen, hit = (weight * label).sum(), 0.0, 0.0, 0.0
    for s in np.unique(score)[::-1]:
        m = score == s
        p = (weight[m] * label[m]).sum()
        seen += weight[m].sum()
        hit += p
        ap += p / total * (hit / seen) if seen else 0.0
    return ap


sc_, lb, rc = g.integers(0, 40, 3000).astype(np.float16), g.random(3000) < 0.2, g.integers(0, 7, 3000)
lb = lb | ((sc_ > 30) & (g.random(3000) < 0.5))
pool, W = SR.Pool(sc_, lb, rc, 7), g.integers(0, 4, (5, 7)).astype(float)
ref = np.array([plain_ap(sc_, lb.astype(float), w[rc]) for w in W])
check(f"AP equals the plain sum on 5 draws (largest difference {np.abs(pool.ap(W) - ref).max():.1e})", np.abs(pool.ap(W) - ref).max() < 1e-12)
bad = SR.Pool(-sc_, lb, rc, 7)
check("planted fault (scores turned round) is seen by that comparison", np.abs(bad.ap(W) - ref).max() > 0.01)

# ------------------------------------------------------------------------------------------------ mark 3 and 4
o, text = judge("m3", sets=sets_file("sets_3.npz", four=with_(np.arange(0, 12), 3)))
check(f"mark 3 fails when four cameras lose {o['cameras']['four']['six_minus_it'][0]:.2f}", marks(o) == "PPFPP" and "without F0" in text)
o, _ = judge("m3_edge", sets=sets_file("sets_3b.npz", one=with_(np.arange(0, 9), 3)))
check(f"mark 3 passes at a loss of {o['cameras']['one']['six_minus_it'][0]:.3f}", o["verdict"]["3"])
o, _ = judge("m4", sets=sets_file("sets_4.npz", no_F0=np.zeros(N, int)))
check(f"mark 4 fails when the car without F0 is only the planner: {o['cameras']['no_F0']['minus_planner']}", marks(o) == "PPPFP")

# ------------------------------------------------------------------------------------------------ mark 5
o, _ = judge("m5_speed", ego=ego_file("ego_5a.npz", follow=0.7))
check("mark 5 fails when the goal follows a false speed by 0.7", marks(o) == "PPPPF" and o["drives_by_the_picture"]["passes_without_the_two"] and not o["drives_by_the_picture"]["passes_false_speed"])
o, _ = judge("m5_ayr", ego=ego_file("ego_5b.npz", ayr_picks=with_(np.arange(0, NE, 3), 3)))
check(f"mark 5 fails when hiding costs {o['drives_by_the_picture']['cond'][SR.CONDS[2]]['minus_as_it_is']}", marks(o) == "PPPPF" and not o["drives_by_the_picture"]["passes_without_the_two"])
o, _ = judge("m5_control", ego=ego_file("ego_5c.npz", as_is=with_(np.arange(0, NE, 5), 3)))
check("mark 5 cannot pass when the run as it is does not repeat the picks", not o["verdict"]["5"] and not o["drives_by_the_picture"]["control_ok"])
o, _ = judge("m5_mark3form", ego=ego_file("ego_5d.npz", twin_weight=0.2))
check("a low weight on the picture's driver fails the form of the old mark 3 and, as built, not mark 5", o["verdict"]["5"] and not o["drives_by_the_picture"]["form_of_mark_3_of_H-HACT2-22"])

# ------------------------------------------------------------------------------------------------ refusals
o_ = np.arange(N)
o_[[3, 4]] = [4, 3]
z = dict(np.load(good["six"]))
refused("shuffled_six", "token_order", six=save("six_shuf.npz", **{k: (v[o_] if v.ndim and len(v) == N else v) for k, v in z.items()}))
c = dict(np.load(good["sets"]))
keep = log != "rec03"
refused("missing_recording", "ZZREFUSE_recording", sets=save("sets_miss.npz", **{k: (v[keep] if v.ndim and len(v) == N else v) for k, v in c.items()}))
refused("missing_set", "ZZREFUSE_cameras", sets=save("sets_noB0.npz", **{k: v for k, v in c.items() if k != "no_B0_score"}))
J2 = J.copy()
J2[0] += 1
refused("other_twins", "ZZREFUSE_twins", ego=ego_file("ego_tw.npz", J_=J2))
refused("hidden_read", "ZZREFUSE_hide", six=save("six_hide.npz", **{**z, "hide": np.array("ayr")}))

# the pick file of one set
with contextlib.redirect_stdout(io.StringIO()):
    SR.main(["res", good["six"], os.path.join(D, "six_res.npz"), "--pack", P])
r = np.load(os.path.join(D, "six_res.npz"))
check("the pick file repeats the picks", np.array_equal(SR.R1.pick(key, r["res"]), GOOD))

for root, dirs, files in os.walk(D, topdown=False):
    for f in files:
        os.remove(os.path.join(root, f))
    os.rmdir(root)
print(f"ZZSIXTEST {sum(CHECKS)} of {len(CHECKS)} checks ok")
sys.exit(0 if all(CHECKS) else 1)
