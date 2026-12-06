import json, os, sys
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
tree = sys.argv[1]
sys.path[:0] = [tree + "/stack", tree + "/stack/scripts", tree]
os.environ["R10BEV_LABELS"] = "/home/nvidia/r8ns/nt/labels/r10_bev/r10_bev_navtrain.npz"
os.environ["R10BEV_LABELS_MD5"] = "25dad256e424e31b4ec2a27018c793c3"
os.environ["R10WPS_LABELS"] = "/home/nvidia/r8ns/nt/labels/r10_wps/r10_wps_navtrain_v2.zip"
os.environ["R10WPS_LABELS_MD5"] = "a47f58b5a04e81a23cb1480df5814daf"
import r10bev_provider as B, r10wps_provider as W
import r10bev_calibrate, r10wps_calibrate
print("IMPORT_OK", B.__file__, W.__file__)
for name, mod, f in (("bev", B, "nt-r10bev-s0"), ("wps", W, "nt-r10wps-s0")):
    doc = json.load(open(f"{tree}/stack/ops/runs.d/{f}.argv.json"))
    argv = doc["argv"] if isinstance(doc, dict) and "argv" in doc else doc
    r = mod.trainer_argv(argv, out_dir="/tmp/r10_dry_unused_" + name)
    a = r[0] if isinstance(r, tuple) else r
    print(name, "argv_resolved_len", len(a), "stray", [t for t in a if "@@FILL" in str(t) or "PENDING" in str(t)])
    print(name, "label tokens", [t for t in a if "r10" in str(t) and ("labels" in str(t) or "md5" in str(t))][:6])
