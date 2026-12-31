"""MM 2026-11-30: two small read inputs for VDAC-TRK, both derived mechanically, both written before any head exists.
1. job_det.json: the CTRL-DET second-pass job = job_navtest.json with only its FIRST 2 logs (job order), every other key unchanged.
2. g0trk_c1.json: vdt_read.py's --g0-json (keys n_match, n_total, second_dump_bit_identical) from the banked tracker verify
   F:/vdactrk_trk_c1/verify/trk_verify.json. Card G0-TRK-C1 (PREREG_VDAC_TRK.md:72): DAC rule on tracked states == tr.dac on 777,344/777,344
   (-> G0_TRK.n_equal / n_proposals) AND a second dump of the first 100 sorted tokens bit-identical (-> G0_TRK_DET: n_compared == 100,
   states_bit_identical AND d0_bit_identical). The source file's sha256 is recorded.
usage: python make_det_inputs.py"""
import hashlib
import json

OUT = "E:/Projects/TanitAD-artifacts/vdactrk/confirm/det/"
job = json.load(open("F:/vdactrk_run/plan/job_navtest.json", encoding="utf-8"))
det = dict(job)
det["logs"] = job["logs"][:2]
n = sum(len(x["tokens"]) for x in det["logs"])
assert [x["log"] for x in det["logs"]] == ["2021.05.25.14.16.10_veh-35_00083_00485", "2021.05.25.14.16.10_veh-35_01100_01664"] and n == 238, n
json.dump(det, open(OUT + "job_det.json", "w", encoding="utf-8"), indent=1)

src = "F:/vdactrk_trk_c1/verify/trk_verify.json"
b = open(src, "rb").read()
v = json.loads(b)
g, d = v["G0_TRK"], v["G0_TRK_DET"]
second = bool(d["n_compared"] == 100 and d["n_tokens_required"] == 100 and not d["missing_in_det_or_full"]
              and d["states_bit_identical"] is True and d["d0_bit_identical"] is True and d["pass"] is True)
out = {"n_match": int(g["n_equal"]), "n_total": int(g["n_proposals"]), "n_mismatch": int(g["n_mismatch"]),
       "second_dump_bit_identical": second, "second_dump_n_tokens": int(d["n_compared"]),
       "source": src, "source_sha256": hashlib.sha256(b).hexdigest(), "source_verdict": v["verdict"],
       "derivation": "make_det_inputs.py: n_match=G0_TRK.n_equal, n_total=G0_TRK.n_proposals, second_dump_bit_identical=G0_TRK_DET all-true over 100 tokens"}
json.dump(out, open(OUT + "g0trk_c1.json", "w", encoding="utf-8"), indent=1)
print("job_det", len(det["logs"]), "logs", n, "tokens; g0", out["n_match"], "/", out["n_total"], "second", second, "src", out["source_sha256"][:12])
