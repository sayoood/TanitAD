"""Simulate bank_gen.cmd_gen's shard scheduler: fake shards, fake free commit, fake clock. Nothing real starts.
Scenario A: never more than max_par running; a low free-commit reading delays starts; shards 0, 2, 3 start once; done shard 1 skipped.
Scenario B (shed, MM 2026-11-29): the first reading with 2 shards live is below --shed-gib, so the YOUNGEST shard is killed and re-queued;
no start inside the cooldown; every shard still completes once; never more than 2 running."""
import os, subprocess, sys, time, types, tempfile

SRC = "F:/TanitAD-scratch/rollhist/lever3/kit/bank_gen.py"
code = open(SRC, encoding="utf-8").read()
assert code.rstrip().endswith("main()")
code = code.rstrip()[:-len("main()")]


def scenario(name, reading):
    ns = {"__name__": "bank_gen_sim", "__file__": SRC}
    exec(compile(code, SRC, "exec"), ns)
    out = tempfile.mkdtemp(prefix="simbank_", dir=os.path.dirname(os.path.abspath(__file__)))
    for ext in (".npz", ".provenance.json"):                         # shard 1 already done
        open(f"{out}/shard_001of004{ext}", "w").write("x")
    clock = {"t": 0.0}
    ns["time"] = types.SimpleNamespace(sleep=lambda s: (clock.__setitem__("t", clock["t"] + s), time.sleep(0.005)), time=lambda: clock["t"],
                                       strftime=time.strftime, gmtime=time.gmtime)
    st = {"live": [], "starts": [], "start_t": [], "maxlive": 0, "kills": [], "done": [], "procs": {}, "n": 0}
    ns["free_commit_gib"] = lambda: reading(st)

    class FakeP:
        def __init__(self, argv, **kw):
            self.k = int(argv[argv.index("--shard") + 1]); self.n = 0; self.killed = False
            st["n"] += 1; self.pid = 1000 + st["n"]; st["procs"][self.pid] = self
            st["starts"].append(self.k); st["start_t"].append(clock["t"]); st["live"].append(self.k); st["maxlive"] = max(st["maxlive"], len(st["live"]))

        def poll(self):
            if self.killed:
                return 1
            self.n += 1
            if self.n >= 6:
                if self.k in st["live"]:
                    st["live"].remove(self.k); st["done"].append(self.k)
                return 0
            return None

        def wait(self):
            return 1 if self.killed else 0

    def fake_run(argv, **kw):
        if argv and argv[0] == "taskkill":
            p = st["procs"][int(argv[argv.index("/PID") + 1])]
            p.killed = True
            if p.k in st["live"]:
                st["live"].remove(p.k)
            st["kills"].append((p.k, clock["t"]))
        return types.SimpleNamespace(returncode=1)

    ns["subprocess"] = types.SimpleNamespace(Popen=FakeP, run=fake_run, STDOUT=subprocess.STDOUT)
    a = types.SimpleNamespace(out=out, shards=4, max_par=2, commit_per_shard_gib=4.4, commit_wait_s=3600, shed_gib=1.5, shed_cooldown_s=1800, seed=0,
                              join="C:/Users/Admin/lever3/merged/join_union.npz", cache="E:/TanitAD-scratch/lever3/cache_union",
                              tracks="C:/Users/Admin/lever3/merged/native_tracks_union.pt", v9=ns["V9"], lead="C:/Users/Admin/lever3/merged/lead_union.npz",
                              speed="C:/Users/Admin/lever3/merged/speed_union.jsonl", threads=4, limit_clips=0, expect_clips=14512, expect_windows=985048)
    rc = ns["cmd_gen"](a)
    for f in os.listdir(out):
        os.remove(os.path.join(out, f))
    os.rmdir(out)
    print(name, "rc", rc, "starts", st["starts"], "done", sorted(st["done"]), "kills", st["kills"], "max running", st["maxlive"])
    return rc, st


calls = {"n": 0}


def read_a(st):
    calls["n"] += 1
    return 3.0 if calls["n"] in (3, 4) else 20.0                      # a start sees low commit twice


rc, st = scenario("A", read_a)
ok_a = sorted(st["starts"]) == [0, 2, 3] and sorted(st["done"]) == [0, 2, 3] and st["maxlive"] <= 2 and not st["kills"] and rc == 1   # rc 1: the faked merge fails
rc, st = scenario("B", lambda st: 1.0 if (len(st["live"]) == 2 and not st["kills"]) else 20.0)
ky, kt = st["kills"][0] if st["kills"] else (None, None)
restart_t = [t for k, t in zip(st["starts"], st["start_t"]) if k == ky][1:] if ky is not None else []
ok_b = (len(st["kills"]) == 1 and ky == st["starts"][1] and sorted(st["done"]) == [0, 2, 3] and st["maxlive"] <= 2 and rc == 1
        and restart_t and all(t >= kt + 1800 for t in restart_t) and all(t >= kt + 1800 for t in st["start_t"][2:]))
print("SIM A", "PASS" if ok_a else "FAIL", "| SIM B", "PASS" if ok_b else "FAIL")
sys.exit(0 if ok_a and ok_b else 1)
