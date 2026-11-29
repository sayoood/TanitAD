"""combine_headconst.py -- card PREREG_V8F_PROOF_ADD154 with amendment 1 (9c88b4fb), HEADCONST10K, section 5: the name and the committed consequence from the
primary pairs VK (grid141 read) and VK-P30 (age read), and the beside words of VM, HE and HV (amendment 1 section 4: each its own word, no consequence of its own).
Tier T1-kin/hb0.2; never driving performance.
  python -I combine_headconst.py --grid READ_GRID.json --p30-vk R.json --p30-vm R.json --p30-he R.json --p30-hv R.json --out HEADCONST10K_RESULT.json"""
import argparse
import io
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "hc"))
import hc_common as HC  # noqa: E402

CONS = {
    "HEADCONST10K-SCENE-CARRIED": "the closing-form condition holds for the head's closing; the coordinating session adopts row 218's consequence (specification section 1, the rule line)",
    "HEADCONST10K-CONSTANT-EXPLAINS": "row 218's gain is not shown to come from the scene; the specification does not adopt the head's closing; next lever: the head with its bias removed (a fixed offset learned offline from the fit clips' labels), its own card",
    "HEADCONST10K-CONSTANT-BETTER": "neither the head's closing nor the constant is adopted by this card; to the PI with the measured cost (a constant closing is a margin, not a read of the lead)",
}
BESIDE = ("VM", "HE", "HV")


def words(blk):
    return {k: HC.u_word(blk["headway"][k]) for k in ("U", "C", "F")}


def name_of(vk, vkp):
    w, pw = words(vk), words(vkp)
    scene = w["U"] == "LOWER" or (pw["C"] == "LOWER" and pw["U"] != "HIGHER")
    better = "HIGHER" in (w["U"], w["C"], pw["U"], pw["C"])
    nm = "HEADCONST10K-SCENE-CARRIED" if scene else ("HEADCONST10K-CONSTANT-BETTER" if better else "HEADCONST10K-CONSTANT-EXPLAINS")
    return nm, {"grid141": w, "P30": pw}


def beside_word(pair, g, p):
    if pair == "VM":
        nm, w = name_of(g, p)
        return "HEADCONST10K-M1-" + nm[len("HEADCONST10K-"):], w
    w = {"grid141": words(g), "P30": words(p)}
    tag = "HB" if pair == "HE" else "HV"
    return "HEADCONST10K-%s-U-%s" % (tag, w["grid141"]["U"]), w


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", required=True)
    for k in ("vk",) + tuple(x.lower() for x in BESIDE):
        ap.add_argument("--p30-" + k, required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    g = HC.jl(a.grid)
    ps = {k: HC.jl(getattr(a, "p30_" + k.lower())) for k in ("VK",) + BESIDE}
    if not (g and g.get("controls_all_pass") is True and all(p and p.get("controls_all_pass") is True for p in ps.values())):
        raise SystemExit("REFUSED: a read whose controls did not all pass has no name")
    nm, w = name_of(g["pairs"]["VK"], ps["VK"]["pair"])
    fam = {k: {"grid141_WORSE": g["checks"][k]["families_WORSE"], "P30_WORSE": ps[k]["checks"]["families_WORSE"],
               "grid141_BETTER": g["checks"][k]["families_BETTER"], "P30_BETTER": ps[k]["checks"]["families_BETTER"]} for k in ("VK",) + BESIDE}
    beside = {}
    for k in BESIDE:
        bw, ww = beside_word(k, g["pairs"][k], ps[k]["pair"])
        beside[k] = {"word": bw, "words": ww, "grid141_headway": g["pairs"][k]["headway"], "P30_headway": ps[k]["pair"]["headway"]}
    res = {"card": "PREREG_V8F_PROOF_ADD154", "amendment": "PREREG_V8F_PROOF_ADD154_AM1 (9c88b4fb)",
           "tier": "T1-kin/hb0.2 (kinematic rollout on the model's own actions; logged camera frames; the lead does not react); never driving performance",
           "estimator": "paired episode-cluster bootstrap pooled over the three model seeds; it answers another draw of episodes", "name": nm, "words": w,
           "consequence": CONS[nm], "families": fam, "beside": beside}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, io.open(a.out, "w", encoding="utf-8", newline="\n"), indent=1)
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
