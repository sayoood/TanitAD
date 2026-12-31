#!/usr/bin/env python3
"""add176_smoke.py -- card ADD176 section 8, the measuring smoke on the pod. Markers: <ADD>/smoke/SMOKE_DONE.txt, SMOKE_STOP.txt (first failure), SMOKE_RESULT.json.
  1. 50 corpus + 50 datascale clips (smallest sha256 of the clip id).
  2. add176_run on them: stage -> build -> E0 re-encode (c1 vs cache_union) -> E1_s0 re-encode, INT clips written -> delete.
  3. hybrid INT cache (100 clips replaced, the rest symlinked to cache_union), c5 on the 100.
  4. 50 training steps of INT_s0's argv on the hybrid cache (only --steps, --cache-dir, --out differ), under the flock: s/step and load time. Not a result about the arm.
  c1b is not run here (the reference tokens are on box 2 only): see HANDOFF.md.
GPU only inside add176_run.gpu_step (flock, PRIORITY yield). No address, port or pod id here."""
import json, os, subprocess, sys, time
sys.dont_write_bytecode = True
_H = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
if _H not in sys.path:
    sys.path.insert(0, _H)
import add176_core as K
import add176_run as R
import add176_finish as FIN
import add176_c5 as C5
import add176_argv as AV

ADD = R.ADD
SM = f"{ADD}/smoke"


def stop(why):
    open(f"{SM}/SMOKE_STOP.txt", "w").write(f"{K.stamp()} {why}\n")
    print("SMOKE STOP", why, flush=True)
    sys.exit(1)


def main():
    os.makedirs(SM, exist_ok=True)
    rows = K.read_manifest(f"{R.UNION}/train/manifest.jsonl")
    clips = K.sample_clips(rows, "corpus", 50) + K.sample_clips(rows, "10k", 50)
    open(f"{SM}/smoke_clips.txt", "w").write("\n".join(clips) + "\n")
    t0 = time.time()
    rc = R.main(["--tag", "smoke", "--clips-file", f"{SM}/smoke_clips.txt", "--steps", "E0:c1,E1_s0:int", "--int-cache", f"{SM}/cache_int"])
    if rc != 0 or not os.path.exists(f"{ADD}/done/smoke/ALL.done"):
        stop(f"add176_run rc {rc}; see {ADD}/done/smoke/STOP.txt and logs/smoke.log")
    blk = json.load(open(f"{ADD}/done/smoke/block_0000.done"))
    e0, e1 = blk["encode"]["E0:c1"], blk["encode"]["E1_s0:int"]
    res = {"started_wall_s": round(time.time() - t0, 1), "clips": {"corpus": 50, "10k": 50}, "stage": blk["stage"], "build": blk["build"],
           "c1": K.c1_verdict(e0["c1_by_part"]), "encode_E0": {k: e0[k] for k in ("frames", "fps", "encode_s", "gpu_held_s")},
           "encode_E1_s0": {k: e1[k] for k in ("frames", "fps", "encode_s", "gpu_held_s")}, "E1_s0_vs_cache_union_informational": e1["c1_by_part"]}
    lora = f"{ADD}/enc/encdist/E1_s0/lora_head_E1_s0.pt"
    fin = FIN.build(f"{SM}/cache_int", R.UNION, "E1_s0", lora, [f"{ADD}/res/smoke/encode_ledger_E1_s0_int.jsonl"], hybrid=True)
    res["int_manifest"] = fin
    res["c5_100_clips"] = C5.run(R.UNION, f"{SM}/cache_int", clips, skip_symlinks=False)
    res["c5_100_clips"]["pool_unchanged"] = len(res["c5_100_clips"]["pool_unchanged"])
    json.dump(res, open(f"{SM}/SMOKE_RESULT.json", "w"), indent=1)
    # 4. 50 steps of INT_s0 on the hybrid cache
    try:
        d = AV.render("/workspace/v8proof/run/argv/CTL_s0.argv.json", 0, f"{SM}/cache_int", f"{SM}/run")
        a = d["argv"]; a[a.index("--steps") + 1] = "50"
        os.makedirs(f"{SM}/argv", exist_ok=True)
        json.dump(d, open(f"{SM}/argv/INT_s0_smoke50.argv.json", "w"), indent=1)
        tree = "/workspace/v8proof/tree_b2"
        args = [R.PY, "-P", f"{tree}/stack/scripts/v8f_mini_train.py"] + a
        t1 = time.time()
        rc, held = R.gpu_step("smoke", "smoke/INT_s0 50 steps", args, f"{SM}/train50.log", f"{ADD}/STOP", kind="train", cwd=f"{tree}/stack/scripts", timeout=2400)
        lg = open(f"{SM}/train50.log", errors="replace").read()
        res["train50"] = {"rc": rc, "gpu_held_s": round(held, 1), "wall_s": round(time.time() - t1, 1), "log_tail": lg[-600:]}
    except Exception as e:                                          # noqa: BLE001
        res["train50"] = {"rc": None, "skipped": f"{type(e).__name__}: {str(e)[:300]}"}
    json.dump(res, open(f"{SM}/SMOKE_RESULT.json", "w"), indent=1)
    open(f"{SM}/SMOKE_DONE.txt", "w").write(f"{K.stamp()} c1 PASS={res['c1']['PASS']} c5 PASS={res['c5_100_clips']['PASS']} train50 rc={res['train50'].get('rc')}\n")
    print("ZZ ADD176 SMOKE DONE ZZ", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
