"""DEEPBANK AM2 control: a shard killed at a chunk boundary and resumed from its banked segments equals the shard run straight through.

A  = straight run (no resume flags: today's code path)
B1 = --resume-every 1 --resume-stop-after 2  (exits 75 right after banking chunks [0, 2))
     its resume dir is copied for the mutant before B2 runs
B2 = the same argv without the stop: resumes at chunk 2
M  = the copy, resumed with --resume-mutant drop-first-segment: MUST differ from A (the comparison can see a resume defect)

PASS = A == B2 on every bank field (bitwise, NaN-aware) + header + the provenance controls, B2 resumed at chunk 2, B2's resume dir deleted,
and M differs. Every run waits for free commit >= 5.5 GiB and is killed below 2.5 GiB (AM1's rule)."""
import json, os, shutil, subprocess, sys, time

import types  # noqa: E402
import numpy as np  # noqa: E402

_src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "db_bank_gen.py"), encoding="utf-8").read()
assert _src.rstrip().endswith("\nmain()"), "db_bank_gen.py tail changed"
DB = types.SimpleNamespace()
_ns = {"__name__": "db_bank_gen_lib"}
exec(compile(_src.rstrip()[:-len("main()")], "db_bank_gen.py", "exec"), _ns)       # the driver calls main() at import; take its constants and helpers only
DB.__dict__.update({k: _ns[k] for k in ("PY", "TREE", "GRID", "INIT", "env", "free_commit_gib")})

ROOT = "C:/Users/Admin/deepbank/amtest"
FIELDS = ["ci", "t0", "tick", "j", "p10f", "pose", "arc", "kin3", "r", "e_lat", "dpsi", "reason"]
PROV_KEYS = ["n_records", "reasons_by_tick", "coverage", "kb0_tick0_identity", "kb1_replay", "controls", "causal_bucket_stats", "content_sha256", "plan"]


def base(out):
    return [DB.PY, DB.TREE + "/stack/scripts/v8f_dagger_bank.py", "gen", "--ckpt", DB.INIT.format(seed=0), "--m2b-argv", "C:/Users/Admin/deepbank/bank/s0/m2b_argv.json",
            "--cache-dir", "E:/TanitAD-scratch/lever3/cache_union", "--tracks", "C:/Users/Admin/lever3/merged/native_tracks_union.pt",
            "--join-train", "C:/Users/Admin/lever3/merged/join_union.npz", "--eval-grid", DB.GRID, "--out-dir", out, "--n-shards", "4", "--device", "cpu", "--threads", "4",
            "--readout", "causal_g", "--acc-gain", "1", "--path-exec", "--kappa-max", "0.2", "--ticks", "1,2,3", "--limit-clips", "8", "--shard", "0"]


def run(name, argv, log):
    while DB.free_commit_gib() < 5.5:
        time.sleep(60)
    log(f"{name}: start, free commit {DB.free_commit_gib():.1f} GiB")
    t = time.time()
    p = subprocess.Popen(argv, env=DB.env(4), cwd=DB.TREE, stdout=open(f"{ROOT}/{name}.log", "w"), stderr=subprocess.STDOUT)
    while p.poll() is None:
        time.sleep(10)
        if DB.free_commit_gib() < 2.5:
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], capture_output=True)
            p.wait()
            log(f"{name}: SHED (free commit below 2.5 GiB)")
            return None
    log(f"{name}: rc {p.returncode} in {time.time() - t:.0f} s")
    return p.returncode


def shard(out):
    z = np.load(f"{out}/shard_000of004.npz")
    prov = json.load(open(f"{out}/shard_000of004.provenance.json", encoding="utf-8"))
    return z, prov


def compare(za, pa, zb, pb):
    diffs = []
    for k in FIELDS:
        a, b = za[k], zb[k]
        if a.dtype != b.dtype or a.shape != b.shape or not np.array_equal(a, b, equal_nan=a.dtype.kind == "f"):
            diffs.append(f"field {k}")
    if bytes(za["header_json"]) != bytes(zb["header_json"]):
        diffs.append("header_json")
    for k in PROV_KEYS:
        if json.dumps(pa.get(k), sort_keys=True, default=str) != json.dumps(pb.get(k), sort_keys=True, default=str):
            diffs.append(f"prov {k}")
    return diffs


def main():
    os.makedirs(ROOT, exist_ok=True)
    lines = []

    def log(s):
        s = f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {s}"
        lines.append(s)
        print(s, flush=True)
    res = {"pass": False}
    for name, argv, want in [("A", base(f"{ROOT}/A"), 0),
                             ("B1", base(f"{ROOT}/B") + ["--resume-dir", f"{ROOT}/B/resume", "--resume-every", "1", "--resume-stop-after", "2"], 75)]:
        for attempt in range(6):
            rc = run(name, argv, log)
            if rc is not None:
                break
        if rc != want:
            res["error"] = f"{name} rc {rc}, expected {want}"
            break
    else:
        st = json.load(open(f"{ROOT}/B/resume/resume_state.json"))
        res["b1_state"] = {"c_done": st["c_done"], "segments": len(st["segments"])}
        shutil.copytree(f"{ROOT}/B/resume", f"{ROOT}/M/resume")
        rc = run("B2", base(f"{ROOT}/B") + ["--resume-dir", f"{ROOT}/B/resume", "--resume-every", "1"], log)
        rcm = run("M", base(f"{ROOT}/M") + ["--resume-dir", f"{ROOT}/M/resume", "--resume-every", "1", "--resume-mutant", "drop-first-segment"], log)
        za, pa = shard(f"{ROOT}/A")
        zb, pb = shard(f"{ROOT}/B")
        zm, pm = shard(f"{ROOT}/M")
        d_ab, d_am = compare(za, pa, zb, pb), compare(za, pa, zm, pm)
        res.update({"rc": {"B2": rc, "M": rcm}, "n_records": pa["n_records"], "chunks": pa["plan"]["chunks"], "kb1_replay_A": pa["kb1_replay"],
                    "diffs_A_vs_B2": d_ab, "diffs_A_vs_M": d_am, "B2_resume": pb.get("resume"), "B2_resume_dir_deleted": not os.path.exists(f"{ROOT}/B/resume"),
                    "content_sha256": {"A": pa["content_sha256"], "B2": pb["content_sha256"], "M": pm["content_sha256"]},
                    "kb5_sha": {"A": pa["controls"]["K-B5"]["log_pose_sha256"], "B2": pb["controls"]["K-B5"]["log_pose_sha256"]}})
        res["pass"] = (rc == 0 and not d_ab and bool(d_am) and (pb.get("resume") or {}).get("resumed_at_chunk") == 2 and res["B2_resume_dir_deleted"])
    res["log"] = lines
    json.dump(res, open(f"{ROOT}/RESULT.json", "w"), indent=1, default=str)
    print("RESUME_EQUIV", "PASS" if res["pass"] else "FAIL", flush=True)
    return 0 if res["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
