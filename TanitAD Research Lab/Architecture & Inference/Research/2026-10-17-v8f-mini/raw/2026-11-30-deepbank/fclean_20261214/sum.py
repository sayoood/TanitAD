import csv, collections, sys
P = ["aside_mm_20261105", "aside_from_E/probe_scratch/trigger_probe2_scratch", "compose_fix",
     "c_moved_20261103/box2_ship/v8foacc_tip_20261026115038", "c_moved_20261103/box2_ship/v8foacc_tip_20261026060843",
     "c_moved_20261103/box2_ship/v8foacc_tip_20261025231906", "c_moved_20261103/box2_ship/tip4",
     "c_moved_20261103/box2_ship/tip5_20261020224142", "c_moved_20261103/box2_ship/v8floraar2_frames_10250614",
     "c_moved_20261103/box2_ship/v8floraar2_frames_10250655", "c_relief_20261111/qland_work_ship_tars/ship_",
     "c_moved_20261103/qland_work/refcv7/launch/tree_", "c_moved_20261103/qland_work/refcv7/gate_r4/tree_tip.tar",
     "c_moved_20261103/qland_work/refcv7/r4/gate_r4.tar"]
s, n = collections.Counter(), collections.Counter()
R = "F:/TanitAD-scratch/"
for fn in ("files.csv", "files2.csv"):
    for k, p, z, m in csv.reader(open("C:/Users/Admin/deepbank/aside_chk/" + fn, newline="", encoding="utf-8")):
        if k == "F":
            for q in P:
                if p[len(R):].startswith(q + ("" if q.endswith(("_", ".tar")) else "/")):
                    s[q] += int(z); n[q] += 1
for q in P:
    print("%14d B %6d files  %s" % (s[q], n[q], q))
print("%14d B total" % sum(s.values()))
