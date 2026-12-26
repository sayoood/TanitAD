"""MM 2026-12-05: a1x_chain.sh + ONE inserted block: after bind, wait for the dev-box evidence (G-SUITE-PINNED PASS) before gate.
Why: bind is ~2 GPU-h and the dev-box half (~1.75 h CPU) runs in parallel; the unmodified chain would run gate right after bind.
python -I mk_waitev.py <in a1x_chain.sh> <out>"""
import sys

src, dst = sys.argv[1], sys.argv[2]
b = open(src, "rb").read()
assert b"\r" not in b
t = b.decode("utf-8")
anchor = '  GA=(gate "${PRE_ARGS[@]}" --pi-cost-approval "$PICOST");'
assert t.count(anchor) == 1
block = (
    '  # ---- MM 2026-12-05 (a1x_chain_cf85_waitev.sh, the ONLY change vs the tool a1x_chain.sh): bind runs on the idle GPU while the\n'
    '  # dev-box half runs; wait here (<= 6 h) for its evidence before gate. A FAIL status exits 7 at once (the gate would refuse it anyway).\n'
    '  w=0; while :; do\n'
    '    st="$(/usr/bin/python3 -I -c \'import json,sys; print(json.load(open(sys.argv[1])).get("status",""))\' "$DEVEV/evidence/G-SUITE-PINNED.json" 2>/dev/null < /dev/null)"\n'
    '    [ "$st" = PASS ] && { say "dev-box evidence PASS: $DEVEV"; break; }\n'
    '    [ -n "$st" ] && { say "dev-box evidence status $st: NOT gating ($DEVEV)"; exit 7; }\n'
    '    [ "$w" -ge 21600 ] && { say "dev-box evidence absent after 6 h: NOT gating ($DEVEV)"; exit 7; }\n'
    '    sleep 120; w=$((w+120)); done\n')
t = t.replace(anchor, block + anchor)
open(dst, "wb").write(t.encode("utf-8"))
print("wrote", dst)
