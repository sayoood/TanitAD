"""hact2_own.py: the labels on a made-up clip with known answers; needs no Thor files."""
import json
import math
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
for d in (HERE, os.path.join(HERE, "..", "scripts")):
    if os.path.exists(os.path.join(d, "hact2_own.py")):
        sys.path.insert(0, d)
        break
import hact2_own as H  # noqa: E402

LEVEL = {"qx": -0.5, "qy": 0.5, "qz": -0.5, "qw": 0.5, "x": 2.0, "y": 0.0, "z": 1.5}      # camera looking straight ahead, level


def straight_log(speed=10.0, t_end=40.0):
    ts = np.arange(0, t_end + 1e-9, 0.01)
    return H.make_log(ts, speed * ts, 0 * ts, 0 * ts, np.full(len(ts), speed), 0 * ts)


def test_cmd_and_next_and_classes():
    assert [H.cmd_of(v) for v in (0.0, 1.0, 2.0, np.nan)] == [1, 0, 2, 3]
    assert H.next_of(0, True, np.nan, np.nan)[0] == 0 and H.next_of(1, False, 1.0, 2.0)[0] == -1
    assert H.next_of(2, True, 8.0, 40.0) == (2, 8.0, 40.0) and H.next_of(5, True, 8.0, 40.0)[0] == -1
    assert H.cls_or_unknown(-100, 5) == -1 and H.cls_or_unknown(2, 5) == 2


def test_camera_geometry():
    rig = H.rig_row(LEVEL)
    uv, front = H.project_np(np.array([[12.0, 0.0], [12.0, 3.0]]), 0.0, rig)
    assert front.all()
    assert abs(uv[0, 0] - 511.5) < 1e-3
    assert abs(uv[0, 1] - (207.5 + H.F_REF * 1.5 / 10.0)) < 1e-3            # the road is 1.5 m below the camera, 10 m ahead
    assert uv[1, 0] < 511.5                                                    # left of the car is left in the picture


def test_projection_equals_the_model():
    torch = pytest.importorskip("torch")
    model = pytest.importorskip("tanitad.models.hact2")
    rig = H.rig_row(dict(LEVEL, qx=-0.497, qy=0.503))
    p = np.array([[8.0, 1.0], [30.0, -6.0], [60.0, 2.0]])
    uv, _ = H.project_np(p, 1.5, rig)
    g, _ = model.project(torch.tensor(p, dtype=torch.float32)[None], torch.full((3,), 1.5), torch.tensor(rig)[None])
    px = (g[0].numpy() + 1) / 2 * np.array([H.IMG_W, H.IMG_H]) - 0.5
    assert np.abs(px - uv).max() < 0.02


def test_state_is_causal_and_coverage_sees_gaps():
    a = straight_log()
    b = {k: v.copy() for k, v in a.items()}
    for k in ("yaw", "v", "ax"):
        b[k][b["ts"] > 5.0] += 3.0
    assert H.causal_state(a, 5.0) == H.causal_state(b, 5.0)
    ts = np.concatenate([np.arange(0, 3, 0.01), np.arange(4.5, 9, 0.01)])
    g = H.make_log(ts, ts, 0 * ts, 0 * ts, ts, ts)
    assert H.covered(g, 0.0, 2.9) and not H.covered(g, 2.0, 6.0) and not H.covered(g, 5.0, 20.0)


def test_driven_left_turn_is_plus_y():
    ts = np.arange(0, 10, 0.01)
    r, w = 20.0, 0.2
    log = H.make_log(ts, r * np.sin(w * ts), r * (1 - np.cos(w * ts)), w * ts, np.full(len(ts), r * w), 0 * ts)
    xy, yaw, v, ok = H.driven(log, 2.0, (1.0,))
    assert ok[0] and abs(yaw[0] - w) < 1e-6 and xy[0, 1] > 0 and abs(xy[0, 0] - r * math.sin(w)) < 1e-4
    assert abs(H.causal_state(log, 2.0)[2] - w) < 1e-6


def agent(x, y, tid, cls="automobile"):
    return {"cx": x, "cy": y, "yaw": 0.0, "l": 4.0, "w": 2.0, "track_id": tid, "cls": cls}


def test_boxes_in_the_frame_of_t0():
    dt, log, k = 0.1, straight_log(10.0), 10
    frames = {}
    for f in range(0, 201):
        ego = 10.0 * f * dt
        ags = [agent(50.0 - ego, 3.0, "parked"), agent(1.5, 0.0, "me"), agent(20.0, -3.0, "runner", "person")]
        ags.append(agent(30.0 + (20.0 if f > k + 15 else 0.0), 8.0, "switch"))
        frames[f] = ags
    world = H.world_agents(frames, log, 0.0, dt)
    box, ok, kind, box_t, ids, cnt = H.scene_boxes(world, log, k, k * dt, dt)
    assert box_t.all() and "me" not in ids and cnt["switched"] == 1
    assert ids[0] == "runner" and kind[0] == 1
    p, r, s = ids.index("parked"), ids.index("runner"), ids.index("switch")
    assert np.abs(box[p][ok[p]][:, 0] - 40.0).max() < 1e-4                      # a parked car does not move in the t0 frame
    assert abs(box[r, H.T_BOX.index(2.0), 0] - 40.0) < 1e-4                     # one that keeps our pace does: 20 m ahead + 20 m driven
    assert ok[s, :4].all() and not ok[s, 4:].any()


def test_pick_frames():
    rows = np.arange(2, 201, 2)
    assert H.pick_frames(rows, 0.1, 201) == [10, 30, 50, 70, 90, 110, 130]
    assert H.pick_frames(rows, 0.1, 40) == [10, 30]


def test_build_end_to_end(tmp_path):
    torch = pytest.importorskip("torch")
    pd = pytest.importorskip("pandas")
    pytest.importorskip("pyarrow")
    import lzma
    clips = {"aaaaaaaa-0000-0000-0000-000000000001": "train", "bbbbbbbb-0000-0000-0000-000000000002": "eval139"}
    dirs = {n: tmp_path / n for n in ("pictures", "ego", "labels", "out")}
    for d in dirs.values():
        d.mkdir()
    (dirs["labels"] / "v10").mkdir()
    n = 100
    for c, split in clips.items():
        t = np.arange(201) * 0.1
        poses = np.stack([10 * t, 0 * t, 0 * t, np.full(201, 10.0)], 1)
        torch.save({"jpeg_len": torch.zeros(201, dtype=torch.int64), "poses": torch.tensor(poses, dtype=torch.float32),
                    "frame": {"height": 416, "width": 1024, "f_ref": H.F_REF, "projection": "cylindrical"}}, dirs["pictures"] / f"{c}.v2ep.pt")
        ts = np.arange(0, 3501) * 0.01
        z = 0 * ts
        pd.DataFrame({"timestamp": (ts * 1e6).astype(np.int64), "qx": z, "qy": z, "qz": z, "qw": z + 1, "x": 10 * ts, "y": z, "vx": z + 10,
                      "vy": z, "vz": z, "ax": z}).to_parquet(dirs["ego"] / f"{c}.parquet")
        rows = {"row__k": 2 * np.arange(1, n + 1, dtype=np.int16), "row__now_s": 0.2 * np.arange(1, n + 1), "row__nav_token": np.zeros(n),
                "row__lat_cls_a": np.full(n, -100, np.int16), "row__lon_cls": np.full(n, 6, np.int16)}
        np.savez(dirs["labels"] / "v10" / f"v10_labels_{split}.npz", clip__sid=[H.clip_sid(c)], clip__row0=[0], clip__n_rows=[n],
                 clip__grid_start_s=[0.0], clip__dt_s=[0.1], **rows)
        part = "train" if split == "train" else "eval"
        m = n + 1
        np.savez(dirs["labels"] / f"strategic_tok_{part}.npz", clip_ids=[c], clip__off=[0], clip__n=[m], g_str_id=np.zeros(m, np.int8),
                 g_valid=np.ones(m, bool), by_time_s=np.full(m, np.nan), within_m=np.full(m, np.nan))
        ck = np.zeros((m, 2, 3))
        ck[:, 0, 0], ck[:, 1, 0] = 150.0, 300.0
        np.savez(dirs["labels"] / f"strategic_geom_{part}.npz", clip_ids=[c], clip__off=[0], clip__n=[m], horizons_s=[15.0, 30.0],
                 ck_xyh=ck, ck_valid=np.ones((m, 2), bool))
    with lzma.open(tmp_path / "agents.jsonl.xz", "wt", encoding="utf-8") as f:
        for c in clips:
            for k in range(1, 201):
                f.write(json.dumps({"clip_id": c, "frame": k, "agents": [agent(30.0, 0.5, "1")]}, separators=(",", ":")) + "\n")
    (tmp_path / "extr.json").write_text(json.dumps({c: LEVEL for c in clips}))
    H.main(["build", "--split", "train", "--out", str(dirs["out"]), "--workers", "2", "--labels", str(dirs["labels"]),
            "--pictures", str(dirs["pictures"]), "--ego", str(dirs["ego"]), "--agents", str(tmp_path / "agents.jsonl.xz"),
            "--extr", str(tmp_path / "extr.json")])
    z = np.load(dirs["out"] / "own_train.npz")
    items = json.load(open(dirs["out"] / "frames.json", encoding="utf-8"))["items"]
    assert len(z["token"]) == 7 and z["token"][0].endswith(":10")
    assert np.load(dirs["out"] / "rig.npy").shape == (len(items), 12)
    assert [items[r][1][2] for r in z["frames"][0]] == [5, 10, 20, 30, 50, 70]
    assert z["far_ok"][0].tolist() == [True, True, True, True] and np.allclose(z["far_xy"][0, :, 0], [100, 150, 200, 300], atol=1e-3)
    assert not z["far_ok"][-1, -1]                                              # 13 s + 30 s is past the 35 s recording
    assert z["box"].shape == (7, 96, 11, 5) and z["box_ok"][0, 0].all() and np.isclose(z["box"][0, 0, 4, 0], 50.0, atol=1e-3)
    assert z["cmd"].tolist() == [1] * 7 and (z["lat"] == -1).all() and (z["light"] == -1).all() and (z["next_id"] == 0).all()
    rep = json.load(open(dirs["out"] / "own_train_checks.json", encoding="utf-8"))
    assert rep["check_path_vs_poses_m"]["max"] < 1e-3 and rep["check_far_vs_geom_30s_m"]["max"] < 1e-3
