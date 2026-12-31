"""ed_lanes.py: new_plans.sh -> new_plans_lanes.sh (the processor side in two lanes) and new_mc.sh -> new_mc_lane.sh (own label per lane). Each edit must hit exactly once. The old failure line in the output file is renamed in place (same length, same file)."""
import os
O = "/home/nvidia/hact/open/"


def edit(src, dst, subs):
    t = open(O + src, encoding="utf-8").read()
    for a, b, n in subs:
        assert t.count(a) == n, (src, a, t.count(a))
        t = t.replace(a, b)
    open(O + dst + ".t", "w", encoding="utf-8", newline="\n").write(t)
    os.replace(O + dst + ".t", O + dst)


edit("new_mc.sh", "new_mc_lane.sh", [("--label r8sel_new$i", "--label r8sel_new${LANE:-}$i", 1)])
edit("new_plans.sh", "new_plans_lanes.sh", [
    ("exec 7> $O/lock.$MODE;", "exec 7> $O/lock.$MODE${LANE:-};", 1),
    ("bash $H/open/new_mc.sh", "bash $H/open/new_mc_lane.sh", 2),
    ("export CUDA_VISIBLE_DEVICES=; for ((k = 0; k < GN; k++)); do G=$O/g$k;", "export CUDA_VISIBLE_DEVICES= LANE; for k in ${KS:?the parts of this lane}; do G=$O/g$k;", 1),
    ("$PY - $O $GN $W2 <<'PY' || die \"one file\"", "[ \"${JOIN:-0}\" = 1 ] || { say \"ZZNEWPLANS_LANE_END ${LANE:-} $KS\"; exit 0; }\n"
     "for ((k = 0; k < GN; k++)); do until [ -s $O/g$k/free.npz ]; do sleep 20; done; done\n$PY - $O $GN $W2 <<'PY' || die \"one file\"", 1),
])
f = O + "new_plans_cpu.out"
with open(f, "r+b") as h:
    d = h.read()
    k = d.find(b"ZZNEWPLANS_FAIL labels 0:")
    if k >= 0:
        h.seek(k)
        h.write(b"ZZNEWPLANS_OLD1")
print("ZZLANES_OK, failure lines left:", open(f, "rb").read().count(b"ZZNEWPLANS_FAIL"))
