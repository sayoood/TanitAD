"""every_read.py NAME : the marks of card H-HACT2-28 (PREREG_HACT2AC.md) for the arm that has every part, put together from what its judges wrote. It computes no score itself.

free/judge_<NAME>six|one/READ_FREE.json  alone with six cameras | with today's picture, against Tp0 (free_judge.py)      mark 1, families on R1
READ_SIX_<NAME>.json                     levels, sets of cameras, sees around, own motion (six_read.py)                   marks 2, 4, 5, 6
READ_SPACE_<NAME>.json                   the levels' own spaces (space_read.py)                                           mark 3
A judge that is missing, or that read another arm, stops the reading: a mark is never passed or failed by default."""
import json
import os
import sys

W = os.environ.get("EVERY_WORK", os.environ.get("HACT_ROOT", "/home/nvidia/hact") + "/work2")
f3 = lambda b: "%+.2f [%+.2f, %+.2f]" % tuple(b[:3])


def marks(six, one, cams, space):
    x, o = six["against"]["P"], cams["levels"]
    care = {k: bool(x[k][2] < 0) for k in ("NC", "DAC", "TTC")}
    lev = {"places": all(o[f"place_{t}s"]["model_minus_table_m"][2] < 0 for t in (10, 20, 30)), "next": o["next"]["right_minus_table"][1] > 0, "names": all(o[k]["mean_over_names"]["difference"][1] > 0 for k in ("lat", "lon"))}
    m = {"1 DRIVES AS WELL": x["PDMS"][0] >= -0.2 and x["PDMS"][1] >= -0.5 and not any(care.values()), "2 LEVELS SAY MORE": all(lev.values()), "3 OWN SPACES HOLD": space["B_no_collapse"],
         "4 ANY CAMERAS": cams["verdict"]["3"] and cams["verdict"]["4"], "5 SEES AROUND": cams["verdict"]["2"], "6 DRIVES BY THE PICTURE": cams["verdict"]["5"]}
    m = {k: bool(v) for k, v in m.items()}
    v = {"ONE MODEL WITH EVERYTHING": all(m[k] for k in m if k[0] in "1234")}
    v["BETTER"] = v["ONE MODEL WITH EVERYTHING"] and bool(x["PDMS"][1] > 0)
    return m, v, {"separated worse": care, "levels": {k: bool(q) for k, q in lev.items()}}


def main(n):
    get = lambda p: json.load(open(os.path.join(W, p), encoding="utf-8"))
    six, one, cams, space = get(f"free/judge_{n}six/READ_FREE.json"), get(f"free/judge_{n}one/READ_FREE.json"), get(f"READ_SIX_{n}.json"), get(f"READ_SPACE_{n}.json")
    for what, q, name in (("alone, six cameras", six, f"{n}six|P"), ("alone, today's picture", one, f"{n}one|P")):
        if name not in q["score"] or "Tp0|P" not in q["score"]:
            raise SystemExit(f"ZZREFUSE_every: {what} is about {sorted(q['score'])}")
    if os.path.basename(cams["files"]["six"]) != f"{n}_d_six.npz" or cams["files"]["twin_name"] != "Tp0" or not space["arm"]["own_space"]:
        raise SystemExit("ZZREFUSE_every: the cameras' or the spaces' judge read another arm")
    m, v, why = marks(six, one, cams, space)
    P, o, t = six["against"]["P"], cams["levels"], []
    t.append(f"card H-HACT2-28, arm {n}, twin Tp0; D 8,424 scenes, 75 recordings; open loop, NAVSIM v1.1 PDMS; paired bootstrap over recordings, 95 %; one training seed")
    t.append(f"1 alone with six cameras {six['score'][n + 'six|P']:.2f} against {six['score']['Tp0|P']:.2f}: {f3(P['PDMS'])}; " + ", ".join(f"{k} {f3(P[k])}" for k in ("NC", "DAC", "TTC", "C", "EP", "direction", "command")))
    t.append(f"  beside: alone with today's picture {one['score'][n + 'one|P']:.2f}: {f3(one['against']['P']['PDMS'])}; with the planner's plans too {f3(six['against']['B']['PDMS'])}; the planner's plans with its ranking {f3(six['against']['A']['PDMS'])}")
    t.append("2 " + "; ".join(f"{s} s off by {o[f'place_{s}s']['model_m'][0]:.1f} m, table {o[f'place_{s}s']['table_m'][0]:.1f}" for s in (10, 20, 30)) + f"; what comes next {o['next']['right'][0]:.1f} % against {o['next']['table_right'][0]:.1f} %; lane changes {o['lane_changes']['said_right']} of {o['lane_changes']['labelled']}; {why['levels']}")
    t.append(f"3 foresees {[space['arm'][f'foresees_{q}'][0] for q in 'OTS']}, numbers in use {space['arm']['effective_numbers']}; upper levels keep what lasts: {space['C_upper_levels_keep_what_lasts']}")
    t.append("4 " + "; ".join(f"{k} {q['PDMS']['value']:.2f}" for k, q in cams["rows"].items()))
    s = cams["sees_around"]["built"]
    t.append(f"5 {'share of the front ' + str([round(x, 3) for x in s['ratio']]) if s['ratio'] else 'no road user'}; 2 s imagined over nothing moves {[round(x, 3) for x in s['gain']] if s['gain'] else None}")
    t.append("6 " + "; ".join(f"{k}: 4 s goal follows by {q['goal_4s_follows'][0]:.2f}" for k, q in cams["drives_by_the_picture"]["false_speed"].items()))
    t.append("ZZEVERYREAD " + " | ".join(f"{k}: {'PASS' if q else 'FAIL'}" for k, q in m.items()) + " | " + " | ".join(f"{k}: {'YES' if q else 'NO'}" for k, q in v.items()) + f" | alone {f3(P['PDMS'])}")
    json.dump({"marks": m, "verdict": v, "why": why}, open(os.path.join(W, f"READ_EVERY_{n}.json"), "w"), indent=1)
    open(os.path.join(W, f"READ_EVERY_{n}.txt"), "w", encoding="utf-8").write("\n".join(t) + "\n")
    print("\n".join(t))


if __name__ == "__main__":
    main(sys.argv[1])
