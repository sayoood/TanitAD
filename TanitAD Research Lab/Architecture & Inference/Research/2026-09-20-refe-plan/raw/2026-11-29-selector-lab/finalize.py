import json
d = "E:/Projects/TanitAD-artifacts/selector_lab/"
r = json.load(open(d + "PART_C.json"))
print({k[:6]: round(v["delta"]["pdms"]["lo_bonf"], 3) for k, v in r["rules"].items()})
s = open(d + "SELECTOR_LAB.md", encoding="utf-8").read()
s = s.replace(" (zeros 1.033 even with no failing proposal in 64... i.e. the pick failed where >=1 proposal failed only partly; note CLEAR means no proposal has NC<1, so these zeros are DAC).", " (CLEAR = no proposal has NC<1, so its 1.033 zero points are DAC failures).")
s = s.replace("the unlock halves at e_miss 0.1-0.15 and is below +1 at e_miss 0.25", "the agg32/gamma-0 unlock falls to about 60 % of the ceiling at e_miss 0.1 and to about 35 % at 0.25")
open(d + "SELECTOR_LAB.md", "w", encoding="utf-8").write(s)
out = {"readme": "merged parts; see SELECTOR_LAB.md", "A": json.load(open(d + "PART_A.json")), "B": json.load(open(d + "PART_B.json")), "C": r}
json.dump(out, open(d + "SELECTOR_LAB.json", "w"), indent=1)
