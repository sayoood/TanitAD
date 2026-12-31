"""Print the R10-RL stage-2 read: clauses, controls, problems, every separated-worse row, and per set/seed the pick scores and the family cells."""
import json
import sys

r = json.load(open(sys.argv[1], encoding="utf-8"))
J = lambda o, n=2500: json.dumps(o, indent=None, default=str)[:n]  # noqa: E731
print("tier", r.get("tier"), "| estimator", J(r.get("estimator"), 300))
print("question_answered", J(r.get("question_answered"), 300))
print("problems", J(r.get("problems"), 600))
print("controls", J(r.get("controls"), 900))
print("run_side", J(r.get("run_side"), 400))
print("key_mismatch", J(r.get("key_mismatch"), 400))
print("\n== OFFLINE-PASS clauses")
for k, v in r["offline_pass"].items():
    print(k, J(v, 900))
print("\n== separated worse rows:", len(r["separated_worse"]))
for row in r["separated_worse"]:
    print(" ", J(row, 400))
print("\n== per set / seed")
for st, sv in r["sets"].items():
    print("SET", st, "keys", sorted(sv.keys()), "floor", J(sv.get("floor"), 300))
    print("  seed_mean", J(sv.get("seed_mean"), 300))
    for s, c in sv["seeds"].items():
        print("  seed", s, "n", c.get("n"), "keys", sorted(c.keys()))
        for g, d in c["paired"].items():
            for sc, x in d.items():
                if isinstance(x, dict) and "delta" in x:
                    print(f"    {g:12s} {sc:22s} d={x['delta']:+.4f} [{x.get('lo', float('nan')):+.4f},{x.get('hi', float('nan')):+.4f}] sepW={x.get('separated_worse')} n={x.get('n')}")
                else:
                    print(f"    {g:12s} {sc:22s} {J(x, 200)}")
        if "arms" in c:
            for arm, a in c["arms"].items():
                print("   arm", arm, J(a.get("pick"), 300))
        print("   GS", J(c.get("GS"), 300))
