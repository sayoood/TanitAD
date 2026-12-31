"""make_probes180.py -- ADD180 (draft) section 2: write next_arms/a180code/PROBES_ADD180.json (the chain's probe / W / pod-path table) from the measured calibrations.
  L1F_s0   the level-1 probe PROBE180_L1_RH_s0.pt (actcons180/probe/L1PROBE180_s0.json): W = 0.0001 c_r1 (the ADD157 coefficient), level 1
  U2_s0    the encoder-response-direction probe PROBE180_U2_RH_s0.pt (actcons180/probe/U2PROBE180_s0.json), level 2: W_u = W_C1P x |w_PROBE179_RH_s0| / |w_U2|
           (the per-metre gradient stiffness of ADD179 C1P_s0, W_C1P = 2.36e-05).
  python -I make_probes180.py"""
import hashlib, json, os, sys

L1 = "F:/TanitAD-scratch/v8proof/actcons180/probe/L1PROBE180_s0.json"
U2 = "F:/TanitAD-scratch/v8proof/actcons180/probe/U2PROBE180_s0.json"
OUT = "F:/TanitAD-scratch/v8proof/next_arms/a180code/PROBES_ADD180.json"
POD = "/workspace/v8proof"
COEF = 0.0001


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def main():
    l1 = json.load(open(L1))
    u2 = json.load(open(U2))
    assert sha(l1["files"]["calibrated"]) == l1["files"]["calibrated_sha256"], "level-1 probe file differs from its record"
    assert sha(u2["probe_file"]) == u2["probe_sha256"], "U2 probe file differs from its record"
    rec = {"probes": {"L1F_s0": l1["files"]["calibrated_sha256"], "U2_s0": u2["probe_sha256"]},
           "w": {"L1F_s0": f"{l1['w_act_cons']:.6g}", "U2_s0": f"{u2['W_u']:.6g}"},
           "probe_path": {"L1F_s0": f"{POD}/a180/probe/PROBE180_L1_RH_s0.pt", "U2_s0": f"{POD}/a180/probe/PROBE180_U2_RH_s0.pt"},
           "level": {"L1F_s0": 1, "U2_s0": 2},
           "coefficient": {"L1F_s0": COEF, "U2_s0": None},
           "c_r": {"L1F_s0": l1["c_r"], "U2_s0": u2["c_u_r"]},
           "sources": {"L1PROBE180_s0.json": sha(L1), "U2PROBE180_s0.json": sha(U2), "tool_sha256": sha(os.path.abspath(__file__))}}
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(rec, open(OUT, "w"), indent=1)
    print(json.dumps(rec, indent=1))


if __name__ == "__main__":
    sys.exit(main())
