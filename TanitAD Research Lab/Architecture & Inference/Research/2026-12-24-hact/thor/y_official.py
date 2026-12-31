"""The official NavSim v2 two-stage scorer (y_score_arm.py = score_arm_thor.py with only the data root and the wrapper folder changed), in shards of whole two-stage groups, 4 at a time.
y_official.py ARM:SEAM ... [--ctl ARM:SEAM on the 204-token subset]"""
import json, subprocess, sys, time
from y_com import *
S = "/home/nvidia/navsim-thor/code/thor/"; LPY = "/home/nvidia/venvs/navsim-cpu/bin/python"
jobs = []
for q in sys.argv[1:]:
    arm, seam = q.split(":")
    if REH:
        shards = [W + "reh_subset.json"]
    elif arm == "CTL":
        shards = [SH + "navhard_subset_200.json"]
    else:
        shards = [SH + f"navhard_shard_{k}of6.json" for k in range(6)]
    for k, s in enumerate(shards):
        n = f"{arm}_k{k}"
        jobs.append((n, [LPY, Y + "y_score_arm.py", "--arm", n, "--seam", seam, "--split", "navhard_two_stage", "--out", W + "scores/" + n, "--exp-tag", "y", "--tokens", s,
                         "--agent-target", "tanitad_seam_agent_ulp.TanitADSeamAgentULP", "--extra-override=+agent.ulp_reference=" + SH + "ulp_reference_navhard_devbox.json", "--extra-override=+agent.atol=1e-9"]))
os.makedirs(W + "scores", exist_ok=True); run, fail, t0 = {}, [], time.time()
while jobs or run:
    while jobs and len(run) < 4:
        n, argv = jobs.pop(0); run[n] = subprocess.Popen(argv, stdout=open(W + f"scores/{n}.driver.txt", "w"), stderr=subprocess.STDOUT, env={**os.environ, "Y_NAV": W + "nv", "PYTHONDONTWRITEBYTECODE": "1"}); print("start", n, flush=True)
    time.sleep(10)
    for n, p in list(run.items()):
        if p.poll() is not None:
            del run[n]; print("end", n, "rc", p.returncode, round(time.time() - t0), "s", open(W + f"scores/{n}.driver.txt").read().strip().splitlines()[-1][:300], flush=True)
            if p.returncode:
                fail.append(n)
    if fail:
        jobs = []
print("ZZY_OFFICIAL", "FAIL " + str(fail) if fail else "done"); sys.exit(1 if fail else 0)
