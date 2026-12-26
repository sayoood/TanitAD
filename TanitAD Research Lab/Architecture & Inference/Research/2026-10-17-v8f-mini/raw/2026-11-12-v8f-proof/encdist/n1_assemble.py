"""n1_assemble.py -- note ADD175_N1 (sha256 81cd8f61...): ADD175's assemble with E1_s2 added to the arm list, written to RESULT_ADD175_N1.json; RESULT_ADD175.json (row 253)
is restored byte for byte afterwards. Then the N1 reading of the note's section 2. Usage: same arguments as `encdist_read.py assemble`."""
import json, os, shutil, sys
sys.dont_write_bytecode = True
_H = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _H)
import encdist_read as R

R.ARMS = tuple(R.ARMS) + ("E1_s2",)
run = sys.argv[sys.argv.index("--run") + 1]
main_res = f"{run}/RESULT_ADD175.json"
keep = main_res + ".row253"
shutil.copyfile(main_res, keep)
try:
    rc = R.main(["assemble"] + sys.argv[1:])
    os.replace(main_res, f"{run}/RESULT_ADD175_N1.json")
finally:
    shutil.copyfile(keep, main_res)
    os.remove(keep)
r = json.load(open(f"{run}/RESULT_ADD175_N1.json"))
name = r["names_MID"].get("E1_s2", "missing")
c = r["contrast_vs_E0"].get("E1_s2", {})
lb_ok = bool(c) and all(c[f"seed{s}"]["ci"][0] > 0 for s in (0, 1))
forgets = bool(r["f1_vs_E0"].get("E1_s2", {}).get("FORGETS", True))
if not lb_ok:
    reading = "N1-DOES-NOT-REPLICATE"
elif forgets:
    reading = "N1-FORGETS"
elif name.endswith("-ENCODED"):
    reading = "N1-REPLICATES"
else:
    reading = "N1-CONTRAST-REPLICATES"
r["N1"] = {"note": "PREREG_V8F_PROOF_ADD175_N1.md", "name_E1_s2": name, "contrast_lb_gt0_both_read_seeds": lb_ok, "f1_forgets": forgets, "reading": reading,
           "row253_verdict_unchanged": "UNDECIDED"}
json.dump(r, open(f"{run}/RESULT_ADD175_N1.json", "w"), indent=1)
print(json.dumps(r["N1"], indent=1))
sys.exit(rc or 0)
