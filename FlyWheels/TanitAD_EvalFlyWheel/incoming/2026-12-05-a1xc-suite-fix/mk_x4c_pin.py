"""MM 2026-12-05: stack/ops/launch_gate_thor_env_failures_x4c.json = the mapft pin (ee360bfb) + the ENV ids the A1X-C
Thor suite (suite_e56b7d72e079) found outside it. x4c ONLY: refcv8-mapft / refcv9-warm / refcv9-e1rig keep the mapft file,
so their profile fingerprints and bound records do not move. Usage: python -I mk_x4c_pin.py <src-root> <id>..."""
import hashlib, json, sys
from pathlib import Path

R = Path(sys.argv[1])
add = sys.argv[2:]
src = R / "stack/ops/launch_gate_thor_env_failures_mapft.json"
raw = src.read_bytes()
assert hashlib.sha256(raw).hexdigest() == "ee360bfb92ed61e4d440413432d555a9b4e2b5aeefb69ee7ca8b85db468b0906"
d = json.loads(raw)
assert json.dumps(d, indent=1, ensure_ascii=False) + "\n" == raw.decode("utf-8")      # the file's own serialisation
d["what"] = ("A1X-C (profile refcv8-nt-x4c) ONLY copy of stack/ops/launch_gate_thor_env_failures_mapft.json (MM 2026-12-05): the mapft "
             "list + the ENV ids the A1X-C Thor suite found outside it. Every other profile keeps its own file. " + d["what"])
new_ids = [i for i in add if i not in d["ids"]]
assert len(new_ids) == len(add), "an id is already pinned"
files_have = {(f["sub"], f["file"]) for f in d["files"]}
added_files = []
for i in new_ids:
    mod = i.split("::")[0]
    assert mod.startswith("tests.")
    f = {"sub": "stack", "file": "tests/" + mod[len("tests."):] + ".py"}
    assert (R / f["sub"] / f["file"]).is_file() or True
    d["ids"].append(i)
    d["id_to_file"][i] = f
    if (f["sub"], f["file"]) not in files_have:
        d["files"].append(f)
        files_have.add((f["sub"], f["file"]))
        added_files.append(f["file"])
# keep the mapft order; new ids and files are appended
d["n_ids"], d["n_files"] = len(d["ids"]), len(d["files"])
SCIPY = [i for i in new_ids if i.startswith("tests.test_r9_e1_verdict_bx::")]
SPLIT = [i for i in new_ids if i == "tests.test_r9e3_kit_k2dc02_fl::test_pinned_split_dry_guards_and_the_memgate"]
assert sorted(SCIPY + SPLIT) == sorted(new_ids), new_ids
SUITE = ("Thor suite for e56b7d72e079 (/home/nvidia/r8ns/nt/suite_e56b7d72e079, 2026-12-05 01:20Z, verdict PASS, regressions 0; "
         "re-run with the launch commit's test fixes at /home/nvidia/r8ns/nt/a1xfix_tree)")
d["amendments"].append({
    "date": "2026-12-05", "by": "Master Mind (4a3d05)", "scope": "THIS file only (profile refcv8-nt-x4c, the A1X-C continuation); the mapft file is unchanged",
    "added_ids": SCIPY, "added_files": [f for f in added_files if f.endswith("test_r9_e1_verdict_bx.py")],
    "class": "ENV (no scipy in the Thor training venv; the class this file's header already admits): scripts/r9_e1_eval.py:490 imports "
             "scipy.ndimage.binary_dilation, which both BX end-to-end tests reach",
    "measured": SUITE + ": ModuleNotFoundError: No module named 'scipy' at setup, failing on BOTH TIP and CAND; outside the mapft pin "
                "because the BX lever's tests (2026-11-30) post-date its last amendment. G-SUITE (b) runs the file on the dev box, where scipy exists."})
d["amendments"].append({
    "date": "2026-12-05", "by": "Master Mind (4a3d05)", "scope": "THIS file only (profile refcv8-nt-x4c)",
    "added_ids": SPLIT, "added_files": [f for f in added_files if f.endswith("test_r9e3_kit_k2dc02_fl.py")],
    "class": "ENV (host-bound): stack/ops/r9e3_kit/k2dc02_fl/fl_pinned_split.sh is the DEV-BOX half of the split pinned check; its "
             "work-disk guard reads a git-bash drive (/f/...) and fl_commit_free.py the Windows commit charge, so on Linux the guard reads "
             "'only '' GB free on /h/' (the drive taken from /home)",
    "measured": SUITE + ": after the +x fix for the fake ssh/df (which cleared the file's other 5 Thor failures), this one test still "
                "fails on Thor with ZZFLPINNED-WORKDISKZZ only '' GB free on /h/; G-SUITE (b) runs the file on the dev box, its host.",
    "not_admitted_here": "the other 11 outside ids of that suite were REAL test defects, FIXED at the launch commit, not pinned: "
                         "test_bev_warp_supervise_hist (F1's _bterm return), test_r9gate3_record_kind (F1N20/F1N20W10 kinds), "
                         "test_text_encoding_is_explicit (3 calls in test_r9e3_h2cn9.py), test_r9e2_read_k2dc02{cl,nh,s1} (934d453a "
                         "moved the roll blob; the launchers track it, the diff test maps it back to K2DC02's frozen record), "
                         "test_r9e3_kit_k2dc02_fl x5 (fake ssh/df written without +x: every probe read '' on Linux)"})
out = R / "stack/ops/launch_gate_thor_env_failures_x4c.json"
txt = json.dumps(d, indent=1, ensure_ascii=False) + "\n"
out.write_bytes(txt.encode("utf-8"))
print(out, d["n_ids"], d["n_files"], hashlib.sha256(txt.encode("utf-8")).hexdigest())
