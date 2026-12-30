"""more_read.py NAME [TWIN FOLDER] : the marks of card H-HACT2-21 (PREREG_HACT2V.md) for the arm that learned from the further moments, put together from what its judges wrote; it computes only the difference on R1 at the chosen prices.

free/judge_<NAME>[six]/READ_FREE.json            alone (P) and with the planner's plans (B) against its twin (free_judge.py)     marks 1 and 2
free/judge_Nu0six_Tp0/, READ_SIX_, READ_SPACE_   Nu0 only: the marks of card H-HACT2-28 again, beside those Uf0 passed            mark 3
Nu0 is read with six cameras, as mark 1 of card H-HACT2-28 is; with today's picture beside. A judge that is missing, or that read another arm, stops the reading."""
import json, os, sys
import numpy as np
H = os.environ.get("HACT_ROOT", "/home/nvidia/hact"); W = os.environ.get("MORE_WORK", H + "/work2") + "/"
f3 = lambda b: "%+.2f [%+.2f, %+.2f]" % tuple(b[:3])
CARE = ("NC", "DAC", "TTC", "direction")


def marks(x, r1, lost=None):
    """``x``: arm minus twin on D, form P; ``r1``: the same on R1 [mean, low, high]; ``lost``: the marks of card H-HACT2-28 the twin passed and the arm fails (None: that card does not speak of this arm)."""
    worse = [k for k in CARE if x[k][2] < 0]
    m = {"1 CLAIM": x["PDMS"][0] >= 0.25 and x["PDMS"][1] > 0, "2 ADOPT": x["PDMS"][0] >= 0.15 and x["PDMS"][1] > 0 and not worse and not r1[2] < 0}
    if lost is not None:
        m["3 NOTHING LOST"] = not lost
    return {k: bool(v) for k, v in m.items()}, worse


def on_r1(new, old, folder):
    """Arm minus twin on R1, each at its own chosen price (R1 is the set the prices were chosen on)."""
    os.environ.update(RUNS=f"{new},{old}", FREE_OUT=W + "free/" + folder)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import free_judge as J
    P = J.pack("r1s0"); S = J.scored("r1s0", P); C = json.load(open(J.O + "choice.json"))["price"]
    return {f: J.boot(J.pdms(S[f"{new}|{f}|{C[new][f]:g}"][0]) - J.pdms(S[f"{old}|{f}|{C[old][f]:g}"][0]), P["log"].astype(str)) for f in "PB"}


def main(n, tw=None, folder=None):
    get = lambda p: json.load(open(W + p, encoding="utf-8")); u = n.startswith("Nu")
    a, b = (f"{n}six", "Uf0six") if u else (n, tw or "Tp0"); folder = folder or f"judge_{a}"; q = get(f"free/{folder}/READ_FREE.json")
    if f"{a}|P" not in q["score"] or f"{b}|P" not in q["score"]:
        raise SystemExit(f"ZZREFUSE_more: {folder} is about {sorted(q['score'])}")
    x, r1, lost, t = q["against"]["P"], on_r1(a, b, folder), None, []
    if u:
        import every_read as E
        d, cams, space = get(f"free/judge_{n}six_Tp0/READ_FREE.json"), get(f"READ_SIX_{n}.json"), get(f"READ_SPACE_{n}.json")
        if f"{a}|P" not in d["score"] or "Tp0|P" not in d["score"] or os.path.basename(cams["files"]["six"]) != f"{n}_d_six.npz" or not space["arm"]["own_space"]:
            raise SystemExit("ZZREFUSE_more: a judge read another arm")
        now, _, why = E.marks(d, None, cams, space); was = get("READ_EVERY_Uf0.json")["marks"]; lost = [k for k in was if was[k] and not now[k]]
    m, worse = marks(x, r1["P"], lost)
    t.append(f"card H-HACT2-21, arm {n}, twin {b}; D 8,424 scenes, 75 recordings; open loop, NAVSIM v1.1 PDMS; paired bootstrap over recordings, 95 %; one training seed")
    t.append(f"alone{' with six cameras' if u else ''} {q['score'][a + '|P']:.2f} against {q['score'][b + '|P']:.2f}: {f3(x['PDMS'])}; " + ", ".join(f"{k} {f3(x[k])}" for k in ("NC", "DAC", "TTC", "C", "EP", "direction", "command")) + f"; separated worse: {worse or 'none'}")
    t.append(f"  with the planner's plans too {q['score'][a + '|B']:.2f}: {f3(q['against']['B']['PDMS'])}; on R1 at the chosen prices P {f3(r1['P'])}, B {f3(r1['B'])}")
    t.append("  by city: " + "; ".join(f"{k} {f3(v)}" for k, v in x["groups"].items() if "-" in k))
    if u:
        o = get(f"free/judge_{n}one/READ_FREE.json"); t.append(f"  alone with today's picture {o['score'][n + 'one|P']:.2f} against {o['score']['Uf0one|P']:.2f}: {f3(o['against']['P']['PDMS'])}; alone with six cameras against Tp0 {f3(d['against']['P']['PDMS'])}")
        t.append("  marks of card H-HACT2-28 now: " + ", ".join(f"{k} {'PASS' if v else 'FAIL'}" for k, v in now.items()) + f"; {why['levels']}; passed by Uf0 and lost: {lost or 'none'}")
    t.append("ZZMOREREAD " + " | ".join(f"{k}: {'PASS' if v else 'FAIL'}" for k, v in m.items()) + f" | alone {f3(x['PDMS'])}")
    json.dump({"marks": m, "worse": worse, "r1": r1, "lost": lost, "P": x["PDMS"]}, open(W + f"READ_MORE_{n}.json", "w"), indent=1); open(W + f"READ_MORE_{n}.txt", "w", encoding="utf-8").write("\n".join(t) + "\n"); print("\n".join(t))


if __name__ == "__main__": main(*sys.argv[1:])
