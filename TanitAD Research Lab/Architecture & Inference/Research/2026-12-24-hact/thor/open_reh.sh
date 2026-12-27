#!/bin/bash
# reh.sh: rehearsal of open_chain.sh without any download and without the GPU
. /home/nvidia/hact/env.sh; export NTR PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=; S=$H/open; R=$S/reh; mkdir -p $R/src $R/g; cd $R
i=0; try() { i=$((i+1)); echo "2026-12-27T00:00:00Z $1" > g/t$i.out; echo "{\"d|all|MOMENTS full3 - Sa0\": {\"PDMS\": $2}}" > g/t$i.json; echo "case $i [$1 | $2] -> $(TOUT=$R/g/t$i.out TJ=$R/g/t$i.json GATE_ONLY=1 WORK_DIR=$R/g bash $S/open_chain.sh 2>&1 | grep -v ARMED | cut -c22-120)"; }
try "ZZTHINREAD MOMENTS COUNT | moments +0.55 [+0.20, +0.90] | recordings x" "[0.55,0.2,0.9]"; try "ZZTHINREAD BETWEEN | moments +0.30 | r" "[0.3,0.1,0.5]"; try "ZZTHINREAD ONLY RECORDINGS COUNT | moments +0.10 | r" "[0.1,-0.1,0.3]"; try "ZZTHIN_FAIL gate refused" "[0.55,0.2,0.9]"; try "ZZTHINREAD MOMENTS COUNT | moments +0.35 | r" "[0.35,0.1,0.6]"; try "ZZTHINREAD MOMENTS COUNT | moments +0.45 | r" "[0.45,-0.1,0.9]"
$LPY - <<'PY'
import json, os, pickle, tarfile, io, hashlib
R = "/home/nvidia/hact/open/reh/"; L = json.load(open(R + "standin_logs.json")); j = json.load(open("/home/nvidia/r8ns/navtrain/frame_bank/index.json"))["tokens"]; pick, want = {}, {}
for g in L:
    q = pickle.load(open(os.environ["NTR"] + f"/navsim_logs/trainval/{g}.pkl", "rb")); at = {x["token"]: k for k, x in enumerate(q)}
    for t, v in j.items():
        if v["log_name"] == g: k = at[t]; f = [str(q[k - 3 + u]["cams"][c]["data_path"]) for u in range(4) for c in ("CAM_L0", "CAM_F0", "CAM_R0")]; pick[t] = [g, f]; want.setdefault(g, set()).update(f)
want["2099.01.01.00.00.00_veh-00_00000_00001"] = {"2099.01.01.00.00.00_veh-00_00000_00001/CAM_F0/x.jpg"}      # a recording that never comes: the chain must go through the whole list
json.dump(pick, open(R + "pick.json", "w")); json.dump({k: sorted(v) for k, v in want.items()}, open(R + "want.json", "w"))
with tarfile.open(R + "src/other.tgz", "w:gz") as o: i = tarfile.TarInfo("openscene-v1.1/sensor_blobs/trainval/2021.01.01.00.00.00_veh-01_00001_00002/CAM_F0/a.jpg"); d = b"\xff\xd8" + b"0" * 5000 + b"\xff\xd9"; i.size = len(d); o.addfile(i, io.BytesIO(d))
r = []
for n, f, ok in (("cam_900", "standin.tgz", 0), ("cam_901", "other.tgz", 1), ("cam_902", "standin.tgz", 1)): b = open(R + "src/" + f, "rb").read(); h = hashlib.sha256(b).hexdigest(); r.append([n, f, h if ok else h[::-1], len(b)])
json.dump(r, open(R + "list.json", "w")); print("moments", len(pick))
PY
python3 $S/rng_serve.py $R/src 8877 & V=$!; sleep 1; TEST=1 URL=http://127.0.0.1:8877 LIST=$R/list.json PICK=$R/pick.json WANT=$R/want.json WORK_DIR=$R/w bash $S/open_chain.sh; kill $V; ls $R/w/keep $R/w/front
