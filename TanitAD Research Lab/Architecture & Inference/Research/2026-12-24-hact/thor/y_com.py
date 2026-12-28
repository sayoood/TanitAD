"""card H-HACT2-24 (PREREG_HACT2Y.md): shared paths. Y_REH=1 runs the rehearsal in p/y/reh, else p/y/full."""
import json, os, sys
H = "/home/nvidia/hact/"; Y = H + "p/y/"; REH = os.environ.get("Y_REH", "") == "1"; W = Y + ("reh/" if REH else "full/"); os.makedirs(W, exist_ok=True)
T = H + "tree_8d02b48e6efa/stack"; RUN = H + "runs2/Tf0/final.pt"; WN = H + "work_nt/"; DINO = "/home/nvidia/tanit-astra-research/models/dinov3_l"
BANK = "/home/nvidia/r8ns/banks/navhard_s2/"; PKL = "/home/nvidia/r8ns/nhwu_assets/openscene/navhard_two_stage/synthetic_scene_pickles/"
NR = "/home/nvidia/r8ns/navtest_read/full/"; SEAM0 = NR + "bridge_navhard/seam_PRIOR_ha0p.npz"; SH = "/home/nvidia/r8ns/nhwu/ship/subsets/"
LOGS = "/home/nvidia/r8ns/navtest/nsdata/openscene/navsim_logs/test/"
YAML = "/home/nvidia/navsim-thor/src/navsim-v2/navsim/planning/script/config/common/train_test_split/navhard_two_stage.yaml"
NPART = 3; NSWAP = 1000


def paths():
    sys.path[:0] = [T, T + "/scripts", os.environ["SC"]]


def state(d, n, sha, eyes):
    json.dump({"n": n, "done": n, "sha": sha, "tap": "14", "d": 96, "patch_grid": "26x64", "eyes": eyes}, open(d + "state.json", "w"))
