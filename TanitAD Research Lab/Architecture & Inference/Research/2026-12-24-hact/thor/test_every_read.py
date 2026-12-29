"""test_every_read.py FOLDER : every_read.py on made-up judge files whose answers are known: each mark once passing and once failing, a missing judge and one about another arm refused. Writes only into FOLDER."""
import copy, json, os, sys
D = sys.argv[1]
os.environ["EVERY_WORK"] = D
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import every_read as E

T = lambda a, b, c: [a, b, c]
free = lambda n: {"score": {f"{n}|P": 94.8, "Tp0|P": 94.84}, "against": {"P": {k: T(-0.04, -0.3, 0.2) for k in ("PDMS", "NC", "DAC", "TTC", "C", "EP", "direction", "command")}, "B": {"PDMS": T(0, -0.2, 0.2)}, "A": {"PDMS": T(0, -0.2, 0.2)}}}
names = lambda d: {"right": T(65, 60, 70), "table_right": T(48, 45, 50), "right_minus_table": T(17, d, 20), "mean_over_names": {"difference": T(10, d, 15)}}
cams = {"files": {"six": "/x/Uf0_d_six.npz", "twin_name": "Tp0"}, "verdict": {str(i): True for i in range(1, 6)}, "rows": {"six": {"PDMS": {"value": 94.5}}}, "sees_around": {"built": {"ratio": T(0.9, 0.85, 0.95), "gain": T(0.1, 0.05, 0.2)}},
        "drives_by_the_picture": {"false_speed": {"speed +20 %": {"goal_4s_follows": T(0.4, 0.3, 0.45)}}},
        "levels": {**{f"place_{t}s": {"model_m": T(8, 7, 9), "table_m": T(21, 20, 22), "model_minus_table_m": T(-13, -14, -12)} for t in (10, 15, 20, 30)}, "next": names(5), "lat": names(5), "lon": names(5), "light": names(5), "lane_changes": {"said_right": 0, "labelled": 94}}}
space = {"arm": {"own_space": True, "effective_numbers": {"O": 20, "T": 20, "S": 12}, **{f"foresees_{q}": T(0.1, 0.05, 0.2) for q in "OTS"}}, "B_no_collapse": True, "C_upper_levels_keep_what_lasts": True}
good = {"free/judge_Uf0six/READ_FREE.json": free("Uf0six"), "free/judge_Uf0one/READ_FREE.json": free("Uf0one"), "READ_SIX_Uf0.json": cams, "READ_SPACE_Uf0.json": space}
bad = []


def case(name, change, want, verdict):
    F = copy.deepcopy(good)
    change(F)
    for p, q in F.items():
        os.makedirs(os.path.dirname(os.path.join(D, p)), exist_ok=True)
        json.dump(q, open(os.path.join(D, p), "w"))
    try:
        E.main("Uf0")
        r = json.load(open(os.path.join(D, "READ_EVERY_Uf0.json")))
        got, v = "".join(k[0] for k, q in r["marks"].items() if not q), (r["verdict"]["ONE MODEL WITH EVERYTHING"], r["verdict"]["BETTER"])
    except SystemExit as e:
        got, v = "refused" if "ZZREFUSE_every" in str(e) else str(e), None
    ok = got == want and v == verdict
    print(("ok   " if ok else "FAIL ") + name, got or "none fails", v)
    if not ok:
        bad.append(name)


S, C = "free/judge_Uf0six/READ_FREE.json", "READ_SIX_Uf0.json"
put = lambda p, *ks: lambda x: lambda F: _set(F[p], ks, x)


def _set(q, ks, x):
    for k in ks[:-1]:
        q = q[k]
    q[ks[-1]] = x


Y, N = (True, False), (False, False)
case("all pass", lambda F: None, "", Y)
case("better", put(S, "against", "P", "PDMS")(T(0.3, 0.05, 0.6)), "", (True, True))
case("1 too low", put(S, "against", "P", "PDMS")(T(-0.21, -0.4, 0.0)), "1", N)
case("1 lower end too low", put(S, "against", "P", "PDMS")(T(-0.1, -0.51, 0.3)), "1", N)
case("1 more collisions", put(S, "against", "P", "NC")(T(-0.3, -0.5, -0.1)), "1", N)
case("2 a place no better", put(C, "levels", "place_30s", "model_minus_table_m")(T(-3, -7, 1)), "2", N)
case("2 what comes next", put(C, "levels", "next", "right_minus_table")(T(3, -1, 7)), "2", N)
case("2 names", put(C, "levels", "lat", "mean_over_names", "difference")(T(3, -1, 7)), "2", N)
case("3 a space collapsed", put("READ_SPACE_Uf0.json", "B_no_collapse")(False), "3", N)
case("4 a set of cameras", put(C, "verdict", "3")(False), "4", N)
case("4 one camera missing", put(C, "verdict", "4")(False), "4", N)
case("5 sees around", put(C, "verdict", "2")(False), "5", Y)
case("6 leans on the motion", put(C, "verdict", "5")(False), "6", Y)
case("cameras' mark 1 is another card's", put(C, "verdict", "1")(False), "", Y)
case("another twin", put(C, "files", "twin_name")("Tf0"), "refused", None)
case("another arm", put(S, "score")({"Vf0six|P": 1, "Tp0|P": 1}), "refused", None)
case("one common space", put("READ_SPACE_Uf0.json", "arm", "own_space")(False), "refused", None)
for p in good:
    os.remove(os.path.join(D, p))
print("ZZTEST", "FAILED " + ", ".join(bad) if bad else "all as expected")
