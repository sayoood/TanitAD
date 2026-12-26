import json, os, sys
T, CFG = sys.argv[1], sys.argv[2]
sys.path[:0] = [T + "/stack", T + "/taniteval", "C:/Users/Admin/l7ns2_work/gpu/pkg/code"]
os.environ.update(TANITAD_REPO=T, R8_LAUNCH_TREE=T, R8_EVAL_KIT="C:/Users/Admin/l6smoke/kit", R8_BATTERY_CODE=sys.argv[3], CUDA_VISIBLE_DEVICES="-1")
import boot8
L = boot8.loader(); cfg = json.load(open(CFG, encoding="utf-8"))
out, rec = L.remap_argv(list(cfg["argv"]))
for k, v in rec["remapped"].items(): print("P", k, v["local"].replace("\\", "/").replace("C:/Users/Admin/l6smoke/kit", "/home/nvidia"))
for x in out:
    if isinstance(x, str) and x.startswith("/"): print("R", x)
