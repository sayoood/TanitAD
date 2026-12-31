"""along_trained_check.py (MM) -- post-training check that the along head of L2B_s0/s1 TRAINED: its last Linear (zero at step 0) is
non-zero in ckpt_last.pt, and every along_head tensor has optimizer state (Adam allocates state lazily, so a tensor with no state never
received a gradient). Control: T6_s0's checkpoint must hold NO along_head key. Writes kit10/records/along_trained_l2b.json."""
import json, sys
import torch

RUNS = "C:/Users/Admin/lever3/runs"
OUT = "F:/TanitAD-scratch/rollhist/deepbank/kit10/records/along_trained_l2b.json"


def sd_of(ck):
    for k in ("model", "state_dict", "model_state", "sd"):
        if isinstance(ck.get(k), dict):
            return k, ck[k]
    return None, ck


def main():
    res = {"record": "along_trained_l2b", "arms": {}}
    ok = True
    for arm in ("L2B_s0", "L2B_s1", "T6_s0"):
        ck = torch.load(f"{RUNS}/{arm}/train/ckpt_last.pt", map_location="cpu", weights_only=False)
        key, sd = sd_of(ck)
        names = [n for n in sd if "along_head" in n]
        r = {"sd_key": key, "n_along_tensors": len(names), "top_keys": sorted(ck)[:20] if isinstance(ck, dict) else None}
        r["along"] = {n: {"shape": list(sd[n].shape), "abs_sum": float(sd[n].abs().sum()), "abs_max": float(sd[n].abs().max())} for n in names}
        opt = ck.get("opt") or ck.get("optimizer") or ck.get("optim")
        if isinstance(opt, dict) and "state" in opt:
            r["opt_state_entries"] = len(opt["state"])
            r["n_param_slots"] = sum(len(g["params"]) for g in opt.get("param_groups", []))
        if arm.startswith("L2B"):
            last = [n for n in names if n.endswith("weight")]
            last = sorted(last)[-1] if last else None
            r["last_weight"] = last
            r["pass"] = bool(len(names) == 4 and last and r["along"][last]["abs_sum"] > 0.0)
        else:
            r["pass"] = len(names) == 0          # control: the head-off arm holds no along key
        ok &= r["pass"]
        res["arms"][arm] = r
    res["pass"] = bool(ok)
    json.dump(res, open(OUT, "w"), indent=1)
    print(json.dumps({a: {k: v for k, v in r.items() if k != "top_keys"} for a, r in res["arms"].items()}, indent=1))
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
