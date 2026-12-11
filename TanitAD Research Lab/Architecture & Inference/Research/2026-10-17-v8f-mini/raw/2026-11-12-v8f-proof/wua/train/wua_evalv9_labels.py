"""wua_evalv9_labels.py -- card ADD161 Amendment 1: arm EVAL-V9 = eval-141 rows of ADD155's WUA_LABELS.npz relabelled by the TRAIN rule.

  python -I wua_evalv9_labels.py   -> C:/Users/Admin/wua_work/evalv9/labels/WUA_LABELS.npz (+ .json)

Same clips, clip_idx, t and names as ADD155's eval labels; lead_present (0 / 1) and lead_gap by leadspeed.token_labels (imported unedited) on the v9
eval lead file (lead_eval139.npz); clips without v9 rows are NaN; every other column NaN.
"""
import hashlib, json, os, sys
sys.dont_write_bytecode = True
import numpy as np

sys.path.insert(0, "F:/TanitAD-scratch/v8proof/rulefc/leadspeed")
import leadspeed as LS  # noqa: E402

EVAL_LAB = "C:/Users/Admin/wua_work/labels/WUA_LABELS.npz"
EVAL_MAN = "E:/Projects/TanitAD-artifacts/sfresh_inputs/cache/eval/manifest.jsonl"
V9 = "C:/Users/Admin/wua_work/train/inputs/lead_eval139.npz"
OUT = "C:/Users/Admin/wua_work/evalv9/labels/WUA_LABELS.npz"


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def main():
    E = np.load(EVAL_LAB, allow_pickle=True)
    names = [str(n) for n in E["names"]]
    ip, ig = names.index("lead_present"), names.index("lead_gap")
    em = {json.loads(l)["clip"]: json.loads(l) for l in open(EVAL_MAN)}
    z = np.load(V9, allow_pickle=True)
    R = {}
    for i, s in enumerate(z["sha12"]):
        R.setdefault(str(s), []).append(i)
    Y = np.full(E["Y"].shape, np.nan)
    n_cl = 0
    for j, c in enumerate(E["clips"]):
        s12 = em[str(c)]["sha12"]
        if s12 not in R:
            continue
        n_cl += 1
        ix = np.array(R[s12])
        m = np.where(E["clip_idx"] == j)[0]
        t = E["t"][m].astype(int)
        pres, gap, _ = LS.token_labels(z["k"][ix], z["has"][ix], z["lead"][ix], z["gap"][ix], int(em[str(c)]["n_frames"]))
        Y[m, ip] = pres[t].astype(float)
        Y[m, ig] = np.where(pres[t], gap[t], np.nan)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    np.savez(OUT, Y=Y, names=np.array(names), clip_idx=E["clip_idx"], t=E["t"], clips=E["clips"])
    info = {"card": "ADD161 AM1", "arm": "EVAL-V9", "n_clips_labelled": n_cl, "n_clips": int(len(E["clips"])), "n_frames": int(len(Y)),
            "lead_present_share": float(np.nanmean(Y[:, ip])), "n_gap": int(np.isfinite(Y[:, ig]).sum()), "sha256": sha(OUT), "v9_sha256": sha(V9),
            "tool_sha256": sha(os.path.abspath(__file__))}
    json.dump(info, open(OUT + ".json", "w"), indent=1)
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
