"""render_s0_early.py -- render runs/D3K_s0/argv.json and runs/D9K_s0/argv.json with bank s0's sha256 before the chain's own render step
(MM 2026-11-29), so the seed-0 selfchecks (the gate's G-DAGGER input and the batch-64 GPU check) can run while bank s1 is generated.
Uses l3_argv.render + verify_one, the same calls and the same json.dump as `l3_argv.py render`, so the chain's later render writes the same bytes.
Refuses if an argv.json exists already with other bytes. Record: kit/RENDER_S0_EARLY.json (sha256 of each file; the chain's render is
checked against it afterwards: argv_identity_after_chain)."""
import hashlib, json, os, sys

KIT = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
sys.path.insert(0, KIT)
import l3_argv as A  # noqa: E402

R = "C:/Users/Admin/lever3"
bank = f"{R}/bank/s0/bank.json"
sha0 = hashlib.sha256(open(bank, "rb").read()).hexdigest()
assert sha0.startswith("21a7c840"), sha0
rec = {"bank_s0_sha256": sha0, "arms": {}}
for arm in ("D3K_s0", "D9K_s0"):
    t = A.render(arm, sha0, R)
    bad = A.verify_one(arm, t, R, sha0)
    assert not bad, (arm, bad)
    p = A.argv_path(arm, R)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    tmp = p + ".tmp_render"
    json.dump({"argv": t}, open(tmp, "w"), indent=1)
    new = open(tmp, "rb").read()
    if os.path.isfile(p) and open(p, "rb").read() != new:
        os.remove(tmp)
        sys.exit(f"REFUSED: {p} exists with other bytes")
    os.replace(tmp, p)
    rec["arms"][arm] = {"argv": p, "sha256": hashlib.sha256(new).hexdigest(), "n_tokens": len(t)}
    print(arm, "wrote", p, rec["arms"][arm]["sha256"][:16])
json.dump(rec, open(f"{KIT}/RENDER_S0_EARLY.json", "w"), indent=1)
