"""Does the navtest code, run on R1, repeat the landed read of R1? Compares inputs, picks and bars; then plants faults in the rehearsal folder and asks the reader for its verdict."""
import json, os, shutil, subprocess, sys, csv, numpy as np
H = "/home/nvidia/hact/"; W, N = H + "work/", H + "work_ntr/"
for s in "01":
    a, b = np.load(W + f"pack_r1s{s}.npz"), np.load(N + f"pack_nts{s}.npz"); same = {k: bool(np.array_equal(a[k], b[k], equal_nan=a[k].dtype.kind == "f")) for k in a.files if k != "frames"}
    print(f"pack seed {s}: columns equal", sum(same.values()), "of", len(same), [k for k, v in same.items() if not v])
    if s == "0":
        A, B = np.load(W + "p26x64/feats.npy", mmap_mode="r"), np.load(N + "p26x64/feats.npy", mmap_mode="r"); PA, PB = np.load(W + "p26x64/pfeats.npy", mmap_mode="r"), np.load(N + "p26x64/pfeats.npy", mmap_mode="r"); ra, rb = np.load(W + "p26x64/rig.npy"), np.load(N + "p26x64/rig.npy")
        i = np.arange(0, len(a["token"]), 40); fa, fb = a["frames"][i, 1], b["frames"][i, 1]; f = lambda x, y: float(np.abs(np.asarray(x, np.float32) - np.asarray(y, np.float32)).max())
        print("frames checked", len(i), "| cells largest difference", f(A[np.sort(fa)][np.argsort(np.argsort(fa))], B[np.sort(fb)][np.argsort(np.argsort(fb))]), "of spread", round(float(np.std(np.asarray(A[np.sort(fa)], np.float32))), 3), "| patches", f(PA[np.sort(fa)][np.argsort(np.argsort(fa))], PB[np.sort(fb)][np.argsort(np.argsort(fb))]), "| camera", f(ra[fa], rb[fb]))
    for r in ("PL0", "PL1", "P0", "P1", "B0", "B1"):
        x, y = np.load(W + f"infer/{r}_r1s{s}.npz")["res"], np.load(N + f"infer/{r}_nts{s}.npz")["res"]; print("  ", r, "seed", s, "largest difference of a residual", float(np.abs(x - y).max()))
R, Q = json.load(open(H + "read/READ_PATH.json")), json.load(open(N + "read/READ_NAVTEST.json"))
row = lambda q: [round(q[k], 4) for k in ("delta", "lo", "hi")]
for n in ("PDMS", "NC", "DAC", "TTC", "EP"): print(n, "PL - planner: landed", row(R["beside"]["PL_minus_base_R1"][n]), "navtest reader", row(Q["bar1_PL_minus_planner"][n]))
print("P - planner landed", row(R["bar1_P_minus_base_R1"]["PDMS"]), "now", row(Q["beside"]["P_minus_planner"]["PDMS"])); print("outcome", Q["outcome"], Q["controls"]["pass"]); print("shared with training, R2, R1 (scenes, logs, recordings)", Q["controls"]["K2_shared_scenes_logs_recordings"])
fam = lambda F, k: json.dumps(F[k], sort_keys=True)
print("families equal", [fam(R["families_R1"], f"PL{t}_vs_base_r1s{s}") == fam(Q["families"], f"PL{t}_vs_planner_nts{s}") for t in "01" for s in "01"])
# planted faults: the reader must see each (R1 is an HAct set, so K2 is False here from the start)
P = N[:-1] + "_bad/"; T = open(H + "TREE_NT").read().strip(); S = T + "/stack/scripts/hact_read.py"
def verdict(name, fault):
    shutil.rmtree(P, ignore_errors=True); subprocess.run(["cp", "-al", N, P], check=True); fault()
    r = subprocess.run([sys.executable, S, "navtest", "--work", P, "--train-work", W, "--taniteval", T + "/taniteval", "--banked", P + "official/banked_nts0.csv", P + "official/banked_nts1.csv", "--official", P + "official", "--expect", "2089", "--out", P + "read_bad"], capture_output=True, text=True, env=dict(os.environ, PYTHONPATH=T + "/stack"))
    if r.returncode: print("fault:", name, "->", (r.stderr or r.stdout).strip().splitlines()[-1][:160]); return
    q = json.load(open(P + "read_bad/READ_NAVTEST.json")); print("fault:", name, "->", q["outcome"], {k: v for k, v in q["controls"]["pass"].items() if not v}, row(q["bar1_PL_minus_planner"]["PDMS"]), flush=True)
def csvfault(f, g):
    rows = list(csv.reader(open(P + f))); g(rows); os.remove(P + f); csv.writer(open(P + f, "w", newline="")).writerows(rows)
def npz(f, g):
    z = dict(np.load(P + f)); g(z); os.remove(P + f); np.savez(P + f, **z)
def one(rows): rows[5][-1] = str(float(rows[5][-1]) - 0.001)
verdict("one banked score 0.1 points off", lambda: csvfault("official/banked_nts0.csv", one)); verdict("one devkit score of PL1 0.1 points off", lambda: csvfault("official/PL1_nts1.csv", one))
verdict("a scene missing in the devkit rows", lambda: csvfault("official/PL0_nts0.csv", lambda r: r.pop(7)))
verdict("untrained model moves one pick", lambda: npz("infer/untrainedPL_nts0.npz", lambda z: z["res"].__setitem__((3, 5, 0), 50.0)))
verdict("scenes of PL0 in another order", lambda: npz("infer/PL0_nts0.npz", lambda z: z.update(token=z["token"][::-1])))
verdict("cells of another drive change nothing", lambda: [npz(f"infer/PL{t}_nts{s}.npz", lambda z: z.update(res_elsewhere=z["res"])) for t in "01" for s in "01"])
def late(): d = json.load(open(P + "dating.json")); d["pass"] = False; os.remove(P + "dating.json"); json.dump(d, open(P + "dating.json", "w"))
verdict("images dated late", late); shutil.rmtree(P); print("ZZREHCHECK_END")
