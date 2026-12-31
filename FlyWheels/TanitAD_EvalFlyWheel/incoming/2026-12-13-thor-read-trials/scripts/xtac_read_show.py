import json
d = json.load(open("F:/TanitAD-scratch/bevtrial/xt/rd/verdict/XTAC_VERDICT.json"))
for k, v in d["controls"].items(): print(v.get("pass"), k, {a: b for a, b in v.items() if a in ("why", "n_bad", "n_unequal", "n_compared", "max_abs_pdms_diff", "differs", "taco", "tack", "rc")})
print(d["status"], d.get("failed_controls"), d["anchor"], d["families"]["complete"], d["families"]["missing"], d.get("headroom_path"))
