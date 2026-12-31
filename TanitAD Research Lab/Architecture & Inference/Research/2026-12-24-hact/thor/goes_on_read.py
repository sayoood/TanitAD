"""goes_on_read.py NAME DRIVER PARENT : the marks of card H-HACT2-29 (PREREG_HACT2AD.md) for the joined run that went on learning. They are the six marks of card H-HACT2-28 (every_read.marks), mark 1 against the best driver so far; beside them what the further training brought against its parent. It computes no score itself.

free/judge_<NAME>six|one/READ_FREE.json            alone with six cameras | with today's picture, against DRIVER (free_judge.py)
free/judge_<NAME>six|one_<PARENT>/READ_FREE.json   the same against PARENT
READ_SIX_<NAME>.json, READ_SPACE_<NAME>.json       levels, sets of cameras, sees around, own motion | the levels' own spaces
A judge that is missing, or that read another arm, stops the reading: a mark is never passed or failed by default."""
import json, os, sys
import every_read as E
W = os.environ.get("EVERY_WORK", os.environ.get("HACT_ROOT", "/home/nvidia/hact") + "/work2")
f3 = lambda b: "%+.2f [%+.2f, %+.2f]" % tuple(b[:3])
TERMS = ("NC", "DAC", "TTC", "C", "EP", "direction", "command")


def main(n, driver, parent):
    get = lambda p: json.load(open(os.path.join(W, p), encoding="utf-8"))
    j = {(s, o): get(f"free/judge_{n}{s}{'' if o == driver else '_' + o}/READ_FREE.json") for s in ("six", "one") for o in (driver, parent)}
    for (s, o), q in j.items():
        want = {f"{n}{s}|P", (o if o == driver else o + s) + "|P"}
        if not want <= set(q["score"]): raise SystemExit(f"ZZREFUSE_goes_on: {n}{s} against {o} is about {sorted(q['score'])}")
    cams, space = get(f"READ_SIX_{n}.json"), get(f"READ_SPACE_{n}.json")
    if os.path.basename(cams["files"]["six"]) != f"{n}_d_six.npz" or cams["files"]["twin_name"] != driver or not space["arm"]["own_space"]:
        raise SystemExit("ZZREFUSE_goes_on: the cameras' or the spaces' judge read another arm")
    m, v, why = E.marks(j["six", driver], j["one", driver], cams, space); was = get(f"READ_EVERY_{parent}.json")["marks"]; t = []
    t.append(f"card H-HACT2-29, arm {n}, best driver {driver}, parent {parent}; D 8,424 scenes, 75 recordings; open loop, NAVSIM v1.1 PDMS; paired bootstrap over recordings, 95 %; one training seed")
    for o in (driver, parent):
        for s, what in (("six", "six cameras"), ("one", "today's picture")):
            q = j[s, o]; P = q["against"]["P"]; b = (o if o == driver else o + s) + "|P"
            t.append(f"alone, {what}, {q['score'][n + s + '|P']:.2f} against {o} {q['score'][b]:.2f}: {f3(P['PDMS'])}; " + ", ".join(f"{k} {f3(P[k])}" for k in TERMS) + f"; separated worse: {[k for k in TERMS if P[k][2] < 0] or 'none'}")
    o = cams["levels"]
    t.append("levels: " + "; ".join(f"{s} s off by {o[f'place_{s}s']['model_m'][0]:.1f} m, table {o[f'place_{s}s']['table_m'][0]:.1f}" for s in (10, 20, 30)) + f"; what comes next {o['next']['right'][0]:.1f} % against {o['next']['table_right'][0]:.1f} %; {why['levels']}")
    t.append("cameras: " + "; ".join(f"{k} {q['PDMS']['value']:.2f}" for k, q in cams["rows"].items()))
    t.append("false speed: " + "; ".join(f"{k}: 4 s goal follows by {q['goal_4s_follows'][0]:.2f}" for k, q in cams["drives_by_the_picture"]["false_speed"].items()))
    t.append(f"passed by {parent} and lost: {[k for k in was if was[k] and not m[k]] or 'none'}; failed by {parent} and won: {[k for k in was if not was[k] and m[k]] or 'none'}")
    t.append("ZZGOONREAD " + " | ".join(f"{k}: {'PASS' if q else 'FAIL'}" for k, q in m.items()) + " | " + " | ".join(f"{k}: {'YES' if q else 'NO'}" for k, q in v.items()) + f" | alone {f3(j['six', driver]['against']['P']['PDMS'])}")
    json.dump({"marks": m, "verdict": v, "why": why, "was": was}, open(os.path.join(W, f"READ_GOES_ON_{n}.json"), "w"), indent=1)
    open(os.path.join(W, f"READ_GOES_ON_{n}.txt"), "w", encoding="utf-8").write("\n".join(t) + "\n"); print("\n".join(t))


if __name__ == "__main__": main(*sys.argv[1:])
