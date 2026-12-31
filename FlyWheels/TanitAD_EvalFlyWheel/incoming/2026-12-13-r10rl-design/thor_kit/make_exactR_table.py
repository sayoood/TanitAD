"""Build the R10-RL pilot's extrinsics table: the A1 table + each NavSim entry's EXACT rotation matrix (D-R10RL-KTRL-DVB-1, 2026-12-16).

    python make_exactR_table.py <tree> <table in> <RIGS_A1.json> <road plane json> <table out> <report out>

For every entry whose ``rig_key`` is in RIGS_A1: REFUSES unless the entry's translation is bit-exact against the bridge's camera
(``f0_sensor2lidar_translation`` with z - road_z, refcv6 ``rig6.rig_camera``), then adds ``R_cam_to_rig`` = the rig record's
``virtual_R_cam_to_lidar`` (the matrix the bridge reads), checked by ``tanitad.data.exact_rotation.from_entry`` (a rotation, and this
entry's own quaternion).  Every other entry is copied unchanged.  The input table is never written; an existing output is refused.
The report carries counts, tolerances and sha256s only (no clip id, no token)."""
import hashlib
import json
import os
import sys


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for c in iter(lambda: fh.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def main(tree, table_in, rigs_p, road_p, table_out, report_out):
    sys.path.insert(0, os.path.join(tree, "stack"))
    import numpy as np
    from tanitad.data import exact_rotation as XR
    from tanitad.data.physicalai import FrontWideExtrinsics
    for p in (table_out, report_out):
        if os.path.exists(p):
            raise SystemExit(f"[exactR] REFUSED: {p} exists (a banked table is never rewritten)")
    table = json.load(open(table_in, encoding="utf-8"))
    rigs = json.load(open(rigs_p, encoding="utf-8"))
    road_z = float(json.load(open(road_p, encoding="utf-8"))["summary"]["median"])
    out, n_r, n_copy, dq_max = {}, 0, 0, 0.0
    for cid, e in table.items():
        rig = rigs.get(e.get("rig_key"))
        if rig is None:
            out[cid] = e
            n_copy += 1
            continue
        f0 = [float(v) for v in rig["f0_sensor2lidar_translation"]]
        if (float(e["x"]), float(e["y"]), float(e["z"])) != (f0[0], f0[1], f0[2] - road_z):
            raise SystemExit("[exactR] REFUSED: an entry's translation is not the bridge camera's bit for bit (another road plane or rig?)")
        base = FrontWideExtrinsics(qx=float(e["qx"]), qy=float(e["qy"]), qz=float(e["qz"]), qw=float(e["qw"]), x=float(e["x"]), y=float(e["y"]), z=float(e["z"]))
        m = rig["virtual_R_cam_to_lidar"]
        XR.from_entry(m, base, where="rig " + str(e.get("rig_key")))
        dq_max = max(dq_max, float(np.abs(np.asarray(m, dtype=np.float64) - base.rotation_cam_to_vehicle()).max()))
        out[cid] = {**e, XR.KEY: [[float(v) for v in row] for row in m]}
        n_r += 1
    tmp = table_out + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(out, fh)
    back = json.load(open(tmp, encoding="utf-8"))
    bad = [k for k, e in out.items() if XR.KEY in e and back[k][XR.KEY] != e[XR.KEY]]
    if bad or len(back) != len(table):
        raise SystemExit("[exactR] REFUSED: the written table does not read back exactly")
    os.replace(tmp, table_out)
    rep = {"schema": "r10rl-exactR/1", "n_entries": len(out), "n_with_exact_R": n_r, "n_copied_unchanged": n_copy,
           "max_abs_quat_vs_matrix": dq_max, "quat_matrix_tol": XR.QUAT_MATRIX_TOL, "ortho_tol": XR.ORTHO_TOL, "road_z": road_z,
           "sha256": {"table_in": sha256(table_in), "rigs": sha256(rigs_p), "road_plane": sha256(road_p), "table_out": sha256(table_out),
                      "exact_rotation_py": sha256(os.path.join(tree, "stack", "tanitad", "data", "exact_rotation.py"))}}
    with open(report_out, "w", encoding="utf-8") as fh:
        json.dump(rep, fh, indent=1, sort_keys=True)
    print(json.dumps({k: rep[k] for k in ("n_entries", "n_with_exact_R", "n_copied_unchanged", "max_abs_quat_vs_matrix")}))
    print("ZZEXACTR-OKZZ")


if __name__ == "__main__":
    if len(sys.argv) != 7:
        raise SystemExit(__doc__)
    main(*sys.argv[1:7])
