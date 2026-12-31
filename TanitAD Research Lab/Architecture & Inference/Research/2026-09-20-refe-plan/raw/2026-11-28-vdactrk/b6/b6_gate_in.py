#!/usr/bin/env python3
"""b6_gate_in.py -- G-IN (CPU): the METADATA route's C1 inputs vs the DB/export route's, on every token where both exist.

Arms (all on the planner's OWN _ego_vec / _command_for / FrameResolver / EYT / CT.read_db, never a re-implementation):
  A  the 13 HC40 logs that have a local nuPlan DB: ALL their label-store tokens that the DB scenario builder yields (build_scenarios_for_log, the training code path).
  B  a navtest sample: one token per navtest log (136), DB route + W3 export (command) vs the navtest metadata pickles.
  R  DELIBERATE REGRESSION: arm A's metadata route with the record one metadata step LATER (shift=+1: its ts, ego dynamics, yaw rate, driving command and frames). Must FAIL (mismatches).
Fields per token: ego 7-vector (float32, bitwise), ego float64 sources, lidar timestamp, pose (informational), yaw rate raw + scaled (float32(YAW_SCALE*x), the shim's rounding), command one-hot,
4 frame paths (string-equal after slash normalisation), per-log calibration (16 floats x 4 cams, exact).
PASS = arms A and B bit-identical on every compared field AND arm R fails.
    b6_gate_in.py --out F:/vdactrk_hc40_c1/gate_in [--max-tokens-per-log N]
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import b6_lib as B  # noqa: E402
import b6_forward as F  # noqa: E402


def norm(p):
    return p.replace("\\", "/")


class Acc:
    def __init__(self):
        self.n = {}
        self.eq = {}
        self.maxd = {}
        self.examples = {}

    def add(self, k, ok, d=None, ex=None):
        self.n[k] = self.n.get(k, 0) + 1
        self.eq[k] = self.eq.get(k, 0) + int(bool(ok))
        if d is not None:
            self.maxd[k] = max(self.maxd.get(k, 0.0), float(d))
        if not ok and len(self.examples.setdefault(k, [])) < 3 and ex is not None:
            self.examples[k].append(ex)

    def rep(self):
        return {k: {"n": self.n[k], "equal": self.eq[k], "max_abs_diff": self.maxd.get(k), "examples": self.examples.get(k, [])} for k in sorted(self.n)}


def compare_token(acc, pre, probe, scale, ego_db, rec, db_yaw, cmd_db, frames_db, tok):
    ego_m = B.make_ego(rec)
    a, b = probe.ego_vec(ego_db), probe.ego_vec(ego_m)
    acc.add(pre + "ego7_bitwise", np.array_equal(a, b), float(np.abs(a.astype(np.float64) - b.astype(np.float64)).max()), (tok, a.tolist(), b.tolist()))
    dv, mv = ego_db.dynamic_car_state, ego_m.dynamic_car_state
    src_db = (dv.rear_axle_velocity_2d.x, dv.rear_axle_velocity_2d.y, dv.rear_axle_acceleration_2d.x, dv.rear_axle_acceleration_2d.y, dv.angular_velocity, ego_db.tire_steering_angle)
    src_m = (mv.rear_axle_velocity_2d.x, mv.rear_axle_velocity_2d.y, mv.rear_axle_acceleration_2d.x, mv.rear_axle_acceleration_2d.y, mv.angular_velocity, ego_m.tire_steering_angle)
    acc.add(pre + "ego_float64_sources", src_db == src_m, max(abs(x - y) for x, y in zip(src_db, src_m)), (tok, src_db, src_m))
    acc.add(pre + "timestamp_us", int(ego_db.time_point.time_us) == int(ego_m.time_point.time_us), abs(int(ego_db.time_point.time_us) - int(ego_m.time_point.time_us)), (tok,))
    pd, pm = ego_db.rear_axle, ego_m.rear_axle
    dpose = max(abs(pd.x - pm.x), abs(pd.y - pm.y), abs(pd.heading - pm.heading))
    acc.add(pre + "pose_xyh_INFO", (pd.x, pd.y, pd.heading) == (pm.x, pm.y, pm.heading), dpose, (tok, dpose))
    acc.add(pre + "yaw_raw", float(db_yaw) == float(rec["yaw_rate"]), abs(float(db_yaw) - float(rec["yaw_rate"])), (tok, db_yaw, rec["yaw_rate"]))
    s_db = np.float32(scale * float(db_yaw))
    s_m = np.float32(scale * float(rec["yaw_rate"]))
    acc.add(pre + "yaw_scaled_f32", s_db == s_m, abs(float(s_db) - float(s_m)), (tok,))
    if cmd_db is None:
        acc.add(pre + "command_second_route_absent_INFO", False, None, (tok,))
    else:
        c1, c2 = probe.command(list(cmd_db)), probe.command(rec["cmd"])
        acc.add(pre + "command_onehot", np.array_equal(c1, c2), float(np.abs(c1 - c2).max()), (tok, list(cmd_db), rec["cmd"]))
    return norm_paths_equal(acc, pre, frames_db, rec, tok)


def norm_paths_equal(acc, pre, frames_db, rec, tok):
    mine = rec["_paths"]
    ok = frames_db is not None and [norm(p) for p in frames_db] == [norm(p) for p in mine]
    acc.add(pre + "frames4_paths", ok, None, (tok, frames_db, mine))


def calib_check(acc, pre, log, db, cal, CT):
    dbc = CT.read_db(db, B.CAMS)
    js = cal.get(log)
    ok = js is not None and all(dbc[c] == js[c] for c in B.CAMS)
    acc.add(pre + "calib_json_vs_db_exact", ok, max((abs(x - y) for c in B.CAMS for x, y in zip(dbc[c], js[c])), default=0.0) if js else None, (log,))
    return dbc


def meta_calib_check(acc, pre, log, meta_dir, dbc, tok):
    """informational: the metadata's own per-frame camera numbers vs the DB camera-table vector (intrinsic/distortion/translation; the quaternion lives only in the DB table)"""
    L = B.load_slim(log, meta_dir)
    f = next(x for x in L if x["token"] == tok)
    d = 0.0
    for c in B.CAMS:
        cm = f["cams"][c]
        K = np.asarray(cm["cam_intrinsic"], float)
        v = [K[0, 0], K[1, 1], K[0, 2], K[1, 2], *np.asarray(cm["distortion"], float).ravel()[:5].tolist(), *np.asarray(cm["sensor2lidar_translation"], float).ravel().tolist()]
        d = max(d, max(abs(x - y) for x, y in zip(v, dbc[c][:12])))
    acc.add(pre + "meta_cams_vs_db_vec12_INFO", d == 0.0, d, (log, d))


def arm_hc40(args, acc_main, acc_reg, hc, idx, cal, probe, scale, CT, EYT, PL, NS, cmds):
    logs = [lg for lg in hc if B.db_path(lg)]
    info = {"logs_with_db": len(logs), "tokens_asked": 0, "tokens_db_scenarios": 0, "per_log": {}}
    for lg in logs:
        db = B.db_path(lg)
        toks_all = B.shard_tokens(lg)
        toks = toks_all[: args.max_tokens_per_log] if args.max_tokens_per_log else toks_all
        info["tokens_asked"] += len(toks)
        scs = {sc._initial_lidar_token: sc for sc in NS.build_scenarios_for_log(db, toks, map_root=B.MAPS, history_rows=1, future_rows=1)}
        info["tokens_db_scenarios"] += len(scs)
        info["per_log"][lg] = [len(toks), len(scs)]
        yaw = EYT.join_rows(db, set(scs))
        recs = B.log_records(lg, B.META_HC40, sorted(scs))
        recs_sh = B.log_records(lg, B.META_HC40, sorted(scs), shift=1)
        fr = PL.FrameResolver(os.path.dirname(db), f"{B.FRAMES_HC40}/{lg}")
        dbc = calib_check(acc_main, "A.", lg, db, cal, CT)
        meta_calib_check(acc_main, "A.", lg, B.META_HC40, dbc, sorted(scs)[0])
        for t in sorted(scs):
            ego_db = sc_ego(scs[t])
            r = recs[t]
            r["_paths"] = B.hc40_paths(idx, lg, t)
            fdb = fr.resolve(lg, int(ego_db.time_point.time_us))
            compare_token(acc_main, "A.", probe, scale, ego_db, r, yaw[t][0], cmds.get(f"{lg}/{t}"), fdb, t)
            rs = recs_sh[t]
            rs["_paths"] = [f"{B.FRAMES_HC40}/{p}" for p in (rs["meta_cams"][c] for c in B.CAMS)]
            compare_token(acc_reg, "R.", probe, scale, ego_db, rs, yaw[t][0], cmds.get(f"{lg}/{t}"), fdb, t)
    return info


def sc_ego(sc):
    return sc.get_ego_state_at_iteration(0)


def arm_navtest(args, acc, cal, probe, scale, CT, EYT, PL, NS):
    sel, tlog, _ = F.navtest_sample(136)
    exp = json.load(gzip.open(B.EXPORT_NT, "rt", encoding="utf-8"))["tokens"]
    ytab, _, ysha = EYT.load(B.YAW_NT)
    info = {"tokens": len(sel), "yaw_table_sha256": ysha, "calib_logs_in_json": 0}
    for t in sel:
        lg = tlog[t]
        db = B.db_path(lg)
        scs = {sc._initial_lidar_token: sc for sc in NS.build_scenarios_for_log(db, [t], map_root=B.MAPS, history_rows=1, future_rows=1)}
        if t not in scs:
            acc.add("B.db_scenario_built", False, None, (t,))
            continue
        acc.add("B.db_scenario_built", True)
        ego_db = sc_ego(scs[t])
        rec = B.log_records(lg, B.META_NT, [t])[t]
        rec["_paths"] = F.nt_paths(rec["meta_cams"], lg)
        fr = PL.FrameResolver(os.path.dirname(db), B.FRAMES_NT)
        fdb = fr.resolve(lg, int(ego_db.time_point.time_us))
        cmd = exp[t]["ego_statuses"][-1]["driving_command"]
        compare_token(acc, "B.", probe, scale, ego_db, rec, ytab[t], cmd, fdb, t)
        dbc = CT.read_db(db, B.CAMS)
        if lg in cal:
            info["calib_logs_in_json"] += 1
            acc.add("B.calib_json_vs_db_exact", all(dbc[c] == cal[lg][c] for c in B.CAMS), None, (lg,))
        meta_calib_check(acc, "B.", lg, B.META_NT, dbc, t)
    return info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=f"{B.OUT}/gate_in")
    ap.add_argument("--max-tokens-per-log", type=int, default=0)
    args = ap.parse_args()
    B.denv()
    B.pk_paths()
    import calib_table as CT
    import ego_yaw_table as EYT
    import navtrain_scenarios as NS
    import planner as PL
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()
    hc = B.read_hc40()
    idx = B.load_index()
    cal = B.load_calib()
    cmds = json.load(open("E:/Projects/TanitAD-artifacts/p6dry/hf/logs/commands.json", encoding="utf-8"))
    probe = F.B.InputProbe()
    scale = float(EYT.YAW_SCALE)
    accA, accR, accB = Acc(), Acc(), Acc()
    infoA = arm_hc40(args, accA, accR, hc, idx, cal, probe, scale, CT, EYT, PL, NS, cmds)
    infoB = arm_navtest(args, accB, cal, probe, scale, CT, EYT, PL, NS)
    A, R, Bn = accA.rep(), accR.rep(), accB.rep()

    def must(rep):
        return {k: v for k, v in rep.items() if "INFO" not in k}

    # the DB route has no command for arm A except commands.json: tokens commands.json lacks give cmd=None -> compare_token would raise; handled by the file having 3479/3482 -> see below
    okA = all(v["equal"] == v["n"] for v in must(A).values())
    okB = all(v["equal"] == v["n"] for v in must(Bn).values())
    reg_detect = {k: R[k]["n"] - R[k]["equal"] for k in ("R.ego7_bitwise", "R.timestamp_us", "R.yaw_raw", "R.frames4_paths") if k in R}
    okR = R["R.timestamp_us"]["equal"] == 0 and R["R.ego7_bitwise"]["equal"] < 0.1 * R["R.ego7_bitwise"]["n"] and R["R.yaw_raw"]["equal"] < 0.1 * R["R.yaw_raw"]["n"]
    verdict = "PASS" if (okA and okB and okR) else "FAIL"
    rep = {"verdict": verdict, "arm_A_hc40_db_logs_bit_identical": okA, "arm_B_navtest_bit_identical": okB, "arm_R_regression_detected": okR, "R_mismatch_counts": reg_detect,
           "A": A, "B": Bn, "R": R, "info_A": infoA, "info_B": infoB, "seconds": round(time.time() - t0, 1), "yaw_scale": scale,
           "frame_index_sha256": B.FRAME_INDEX_SHA, "calib_sha256": B.sha256_file(B.CALIB)}
    json.dump(rep, open(f"{args.out}/g_in.json", "w"), indent=1)
    print(json.dumps({k: rep[k] for k in ("verdict", "arm_A_hc40_db_logs_bit_identical", "arm_B_navtest_bit_identical", "arm_R_regression_detected", "R_mismatch_counts")}, indent=1))
    for nm, r_ in (("A", A), ("B", Bn), ("R", R)):
        for k, v in r_.items():
            print(f"  {k:42s} {v['equal']}/{v['n']}  max|d| {v['max_abs_diff']}")
    print("ZZG_IN_" + verdict)
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
