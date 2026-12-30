"""``hact2_around.py`` with made-up cameras and pictures. Every property has a deliberate fault beside it that turns the same check red (named ``FAULT`` in the test)."""
import glob
import io
import json
import math
import os
import pickle
import sys
import tarfile

import numpy as np
import pytest
import torch
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
import hact2_around as A  # noqa: E402
import hact2_data as D2  # noqa: E402
from tanitad.models import hact2 as H  # noqa: E402

K = np.array([[1545.0, 0, 960], [0, 1545.0, 560], [0, 0, 1]])
D = np.array([-0.356123, 0.172545, -0.00213, 0.000464, -0.05231])
YAW = {"L0": 55.2, "R0": -55.2, "L1": 112.0, "R1": -112.0, "B0": 180.0}    # degrees, left positive
PLACE = {"L0": [1.65, 0.14, 1.52], "R0": [1.63, -0.16, 1.53], "L1": [1.30, 0.67, 1.41], "R1": [1.26, -0.63, 1.41], "B0": [-0.49, 0.0, 1.49]}


def rotation(yaw_deg, pitch_deg=1.0):
    y, p = math.radians(yaw_deg), math.radians(pitch_deg)
    fwd = np.array([math.cos(y) * math.cos(p), math.sin(y) * math.cos(p), math.sin(p)])
    right = np.array([math.sin(y), -math.cos(y), 0.0])
    return np.stack([right, np.cross(fwd, right), fwd], 1)


def camera(c):
    return {"data_path": None, "cam_intrinsic": K.copy(), "distortion": D.copy(), "sensor2lidar_rotation": rotation(YAW[c]), "sensor2lidar_translation": np.array(PLACE[c])}


def own_distort(x, y):
    k1, k2, p1, p2, k3 = D
    r2 = x * x + y * y
    rad = 1 + k1 * r2 + k2 * r2 ** 2 + k3 * r2 ** 3
    return x * rad + 2 * p1 * x * y + p2 * (r2 + 2 * x * x), y * rad + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y


def ray_of(u, v, c):
    """The car-frame ray through pixel (u, v) of the recorded picture, by the test's own inversion."""
    xd, yd = (u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1]
    x, y = xd, yd
    for _ in range(100):
        a, b = own_distort(x, y)
        x, y = x + (xd - a), y + (yd - b)
    d = rotation(YAW[c]) @ np.array([x, y, 1.0])
    return d / np.linalg.norm(d)


def as_stored(d: Image.Image, c: str) -> bytes:
    """``open_cut2.small``: 544 x 306, the outer part of front left and right, JPEG 85."""
    im = d.resize(A.SMALL, Image.LANCZOS)
    if c in ("L0", "R0"):
        a, b = {"L0": (0, 283), "R0": (261, 544)}[c]
        im = im.crop((a, 0, b, A.SMALL[1]))
    o = io.BytesIO()
    im.save(o, "JPEG", quality=95)
    return o.getvalue()


def dots(c):
    """Three places of the recorded picture that lie in the kept part."""
    us = {"L0": (120, 500, 880), "R0": (1040, 1400, 1800)}.get(c, (130, 960, 1790))
    return [(us[0], 250), (us[1], 540), (us[2], 850)]


#: road users of the made-up recordings: name, kind name, place in the t0 frame at ``m`` half seconds from t0
TRACKS = {"cross": ("vehicle", lambda m: (-20 + 1.5 * m, 3.0)),          # behind the pack's window until m = 5, in it from m = 6
          "edge": ("pedestrian", lambda m: (-12.0, -5.0)),                # exactly on the border: behind
          "far": ("traffic_cone", lambda m: (-44.0 - 0.8 * m, 8.0)),      # leaves the rear window after m = 1
          "ahead": ("vehicle", lambda m: (20.0, 0.0)), "side": ("vehicle", lambda m: (5.0, 29.5)),
          "wide": ("vehicle", lambda m: (-20.0, 31.0))}                   # outside both
SPEED = 2.5                                                              # metres the car drives in half a second


def recording(tmp, pictures=True, gap_us=500000, drop=(), names=("rec",), psi=0.0, turn=0.0):
    """Made-up recordings of 14 frames (0.5 s before t0, t0, 6 s after), one archive and a pack with one scene each: (pack, folder of archives, logs)."""
    logs, tars = os.path.join(tmp, "logs"), os.path.join(tmp, "tars")
    os.makedirs(logs), os.makedirs(tars)
    members, tokens = [], []
    for n, rec in enumerate(names):
        frames, pre = [], "" if n == 0 else rec + "_"
        tokens.append(pre + "t_now")
        for j in range(14):
            m, tok = j - 1, pre + {0: "t_early", 1: "t_now"}.get(j, "f%d" % j)
            yaw = psi + turn * m
            at = (100 + SPEED * m * math.cos(psi), 200 + SPEED * m * math.sin(psi))
            boxes, kinds, ids = [], [], []
            for name, (kind, where) in TRACKS.items():
                x, y = where(m)
                boxes.append([x - SPEED * m, y + n, 0.0, 4.5, 2.0, 1.6, 0.2])
                kinds.append(kind)
                ids.append(name)
            f = {"token": tok, "timestamp": 10_000_000 + (m * 500000 if m >= 0 else -gap_us), "ego2global_translation": [at[0], at[1], 0.0],
                 "ego2global_rotation": [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)], "map_location": "made-up",
                 "anns": {"gt_boxes": np.array(boxes), "gt_names": np.array(kinds), "track_tokens": np.array(ids)}}
            if j < 2:
                f["cams"] = {}
                for c in A.CAMS:
                    e = camera(c)
                    e["data_path"] = "%s/CAM_%s/%s.jpg" % (rec, c, tok)
                    f["cams"]["CAM_" + c] = e
                    im = Image.new("RGB", A.SRC, (0, 0, 0))
                    draw = ImageDraw.Draw(im)
                    for u, v in dots(c):
                        draw.ellipse([u - 14, v - 14 + 4 * j, u + 14, v + 14 + 4 * j], fill=(255, 255, 255))
                    if c not in drop:
                        members.append((e["data_path"], as_stored(im, c)))
            frames.append(f)
        with open(os.path.join(logs, rec + ".pkl"), "wb") as h:
            pickle.dump(frames, h)
    if pictures:
        with tarfile.open(os.path.join(tars, "cam_000.tar"), "w") as f:
            for name, d in members:
                i = tarfile.TarInfo("cam_000/" + name)
                i.size = len(d)
                f.addfile(i, io.BytesIO(d))
        with open(os.path.join(tars, "cam_000.json"), "w", encoding="utf-8") as f:
            json.dump({"recordings": list(names), "broken": 0}, f)
    pack = os.path.join(tmp, "pack.npz")
    np.savez(pack, token=np.array(tokens), log=np.array(list(names)), box_t=np.ones((len(names), len(D2.T_BOX)), bool))
    return pack, tars, logs


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    tmp = str(tmp_path_factory.mktemp("around"))
    pack, tars, logs = recording(tmp)
    out = os.path.join(tmp, "list.npz")
    rec = A.make_list(pack, tars, out, logs=logs)
    return A.Around(out, np.array(["t_now"]), "cpu"), rec, out, tars


def blobs(tile: np.ndarray, near: list) -> list:
    """Centres of the bright dots of a tile that lie near the given places."""
    g = tile.astype(np.float64).mean(-1)
    yy, xx = np.mgrid[:g.shape[0], :g.shape[1]]
    out = []
    for u, v in near:
        m = ((xx - u) ** 2 + (yy - v) ** 2 < 12 ** 2) & (g > 20)
        w = g * m
        out.append((float((w * xx).sum() / w.sum()), float((w * yy).sum() / w.sum())) if w.sum() else (1e9, 1e9))
    return out


def predicted(around, i, c, frame):
    """Where ``hact2.project`` puts the dots of picture ``i`` through the tile's own camera, in tile pixels."""
    rig = around.rig[i:i + 1]
    out = []
    for u, v in dots(c):
        d = ray_of(u, v + 4 * frame, c)
        P = torch.tensor(np.array(PLACE[c]) + 10 * d, dtype=torch.float32)
        g, ok = H.project(P[None, None, :2], (P[2] - H.ROAD_Z).reshape(1), rig)
        assert bool(ok[0, 0])
        cu, cv = (float(g[0, 0, 0]) + 1) / 2 * H.IMG_W - 0.5, (float(g[0, 0, 1]) + 1) / 2 * H.IMG_H - 0.5
        out.append((cu - 16 * (32 - A.WIDE[c] // 2), cv - 16 * A.ROWS[0]))
    return out


def worst(around, frame=1) -> float:
    e = 0.0
    for k, c in enumerate(A.CAMS):
        i = int(around.where[0, frame, k])
        t, _ = around.tiles(k, around.picture(i)[None], torch.tensor([i]))
        want = predicted(around, i, c, frame)
        e = max(e, max(math.hypot(a - x, b - y) for (a, b), (x, y) in zip(blobs(t[0].numpy(), want), want)))
    return e


def test_shapes_of_the_tiles():
    assert A.CAMS == ("L0", "R0", "L1", "R1", "B0") and A.GRID == H.GRID and set(A.WIDE) == set(A.CAMS)
    assert all(w % 2 == 0 and 0 < w <= 64 for w in A.WIDE.values())                  # FAULT: an odd width puts a tile off the patch grid
    assert A.ROWS[0] >= 0 and A.ROWS[0] + A.ROWS[1] <= 26
    assert A.CROP["L0"] == (0, 283) and A.CROP["R0"] == (261, 544)                  # as open_cut2.OUTER stores them


def test_undistort_is_the_inverse_of_distort():
    x, y = np.meshgrid(np.linspace(-0.75, 0.75, 31), np.linspace(-0.4, 0.4, 17))
    xd, yd = own_distort(x, y)
    a, b = A.undistort(xd, yd, D)
    assert max(np.abs(a - x).max(), np.abs(b - y).max()) < 1e-9
    a, b = A.undistort(xd, yd, D[[1, 0, 2, 3, 4]])                                  # FAULT: the first two numbers swapped
    assert np.abs(a - x).max() > 0.01


def test_the_tile_camera_looks_at_the_middle_of_the_stored_picture():
    calib = np.stack([A.calibration(camera(c)) for c in A.CAMS])
    turn = {c: float(A.middle(calib[k:k + 1], c)[0]) for k, c in enumerate(A.CAMS)}
    assert turn["L0"] < -0.2 and turn["R0"] > 0.2 and abs(turn["L1"]) < 0.01 and abs(turn["B0"]) < 0.01

    def inside(c, t):
        a, b = A.CROP[c]
        edges = np.array([a, b]) * A.SRC[0] / A.SMALL[0] - 0.5
        x, _ = A.undistort((edges - K[0, 2]) / K[0, 0], np.zeros(2), D)
        half = A.WIDE[c] * 16 / 2 / H.F_REF
        return np.abs(np.arctan(x) - t).max() <= half + 0.01
    assert all(inside(c, turn[c]) for c in A.CAMS)
    assert not inside("L0", 0.0)                                                    # FAULT: not turned, the outer edge falls off the tile


def test_a_point_of_the_recorded_picture_lands_on_its_place_in_the_tile(made):
    around = made[0]
    for f in (0, 1):
        assert worst(around, f) < 0.5


def test_a_wrong_calibration_or_crop_moves_the_points(made, monkeypatch):
    around = made[0]
    keep, around.calib = around.calib, around.calib.copy()
    around.calib[:, 4:9] = 0                                                        # FAULT: no undistortion
    around._grids.clear()
    assert worst(around) > 2
    around.calib = keep
    around._grids.clear()
    monkeypatch.setitem(A.CROP, "R0", (251, 534))                                   # FAULT: ten columns off where the outer part begins
    around._grids.clear()
    assert worst(around) > 2
    monkeypatch.undo()
    around._grids.clear()
    assert worst(around) < 0.5


def test_ok_is_the_covered_patches_in_the_middle_columns(made):
    around = made[0]
    for k, c in enumerate(A.CAMS):
        i = int(around.where[0, 1, k])
        shape = around.picture(i).shape
        t, ok = around.tiles(k, torch.full((1, *shape), 255, dtype=torch.uint8), torch.tensor([i]))
        w, (r0, h) = A.WIDE[c], A.ROWS
        assert t.shape == (1, 16 * h, 16 * w, 3) and t.dtype == torch.uint8 and ok.shape == (1, 26, 64) and ok.dtype == torch.bool
        assert set(np.unique(t.numpy()).tolist()) <= {0, 255} and (t == 0).any()      # black where the camera sees nothing
        share = torch.nn.functional.avg_pool2d((t[0, ..., 0] > 0).float()[None, None], 16)[0, 0]
        want = torch.zeros(26, 64, dtype=torch.bool)
        want[r0:r0 + h, 32 - w // 2:32 + w // 2] = share >= 0.9 - 1e-6
        assert torch.equal(ok[0], want)
        assert ok[0, 8:18, 32 - w // 2 + 2:32 + w // 2 - 2].all() and not ok[0, :, :32 - w // 2].any() and not ok[0, :, 32 + w // 2:].any()
        loose = want.clone()
        loose[r0:r0 + h, 32 - w // 2:32 + w // 2] = share >= 0.5
        assert not torch.equal(ok[0], loose)                                        # FAULT: half a patch would be enough


def test_picture_reads_the_archive_by_offset_also_in_forked_workers(made):
    around, _, _, tars = made
    with tarfile.open(os.path.join(tars, "cam_000.tar")) as f:
        direct = {m.name.split("/", 1)[1]: np.array(Image.open(io.BytesIO(f.extractfile(m).read()))) for m in f.getmembers()}
    n = len(around.off)
    assert n == 10

    class Read(torch.utils.data.Dataset):
        def __len__(self):
            return n

        def __getitem__(self, i):
            return around.picture(i).float().mean(), around.picture(i)[100:110, 100:110]
    with np.load(made[2]) as z:
        names = z["pic_path"].tolist()
    for i, (mean, part) in enumerate(torch.utils.data.DataLoader(Read(), batch_size=None, num_workers=2, multiprocessing_context="fork")):
        assert np.array_equal(around.picture(i).numpy(), direct[names[i]]) and torch.equal(part, around.picture(i)[100:110, 100:110])
    keep = around.off.copy()
    around.off[0] += 700                                                            # FAULT: a wrong offset is not a picture
    with pytest.raises(Exception):
        around.picture(0)
    around.off[:] = keep


def test_where_and_the_earlier_picture(made, tmp_path):
    around = made[0]
    assert around.where.shape == (1, 2, 5) and around.where.dtype == np.int64 and (around.where >= 0).all() and around.complete
    with np.load(made[2]) as z:
        p = z["pic_path"][z["where"][0]]
    assert all("t_early" in x for x in p[0]) and all("t_now" in x for x in p[1]) and all("/CAM_%s/" % c in x for c, x in zip(A.CAMS, p[1]))
    pack, tars, logs = recording(str(tmp_path), gap_us=1_000_000)                    # FAULT: the earlier frame stands 1 s back
    A.make_list(pack, tars, str(tmp_path / "l.npz"), logs=logs)
    w = A.Around(str(tmp_path / "l.npz"), np.array(["t_now"]), "cpu").where
    assert (w[0, 0] == -1).all() and (w[0, 1] >= 0).all()


def test_two_lists_and_refusals(made, tmp_path):
    around, _, out, _ = made
    two = A.Around(out + "," + out, np.array(["t_now", "t_now"]), "cpu")
    assert np.array_equal(two.where[0], around.where[0]) and len(two.off) == 2 * len(around.off) and two.rig.shape == (20, 12)
    with pytest.raises(SystemExit, match="ZZREFUSE_around"):                          # FAULT: a scene that is in no list
        A.Around(out, np.array(["t_now", "other"]), "cpu")
    i = int(around.where[0, 1, 2])
    im = around.picture(i)[None]
    with pytest.raises(SystemExit, match="ZZREFUSE_around"):                          # FAULT: a picture of L1 handed in as R1
        around.tiles(3, im, torch.tensor([i]))
    with pytest.raises(SystemExit, match="ZZREFUSE_around"):                          # FAULT: a whole picture where the outer part belongs
        around.tiles(0, im, torch.tensor([i]))
    t, ok = around.tiles(2, im[:0], torch.tensor([], dtype=torch.long))
    assert t.shape == (0, 16 * A.ROWS[1], 16 * A.WIDE["L1"], 3) and ok.shape == (0, 26, 64)


def test_a_list_is_not_complete_while_an_archive_is_not_there(made, tmp_path):
    assert made[1]["complete"] and made[1]["pictures missing"] == 0
    pack, tars, logs = recording(str(tmp_path), pictures=False)                       # FAULT: the archive has not arrived
    out = str(tmp_path / "l.npz")
    with pytest.raises(SystemExit, match="ZZREFUSE_around_incomplete"):
        A.make_list(pack, tars, out, logs=logs)
    assert not os.path.exists(out)
    rec = A.make_list(pack, tars, out, partial=True, logs=logs)
    assert not rec["complete"] and rec["recordings in no archive"] == 1 and rec["pictures missing"] == 10
    a = A.Around(out, np.array(["t_now"]), "cpu")
    assert not a.complete and (a.where == -1).all() and a.rig.shape == (0, 12)


def test_scenes_with_front_pictures_only_say_so_and_keep_the_road_users_behind(tmp_path):
    """Red with: the flag not written, the road users left out, or such a list made by accident (archives named beside it, or none named without saying so)."""
    pack, tars, logs = recording(str(tmp_path))
    out, whole = str(tmp_path / "f.npz"), str(tmp_path / "w.npz")
    A.make_list(pack, tars, whole, logs=logs)
    rec = A.make_list(pack, "", out, logs=logs, front_only=True)
    assert rec["front_only"] and rec["pictures found"] == 0 and rec["scenes with none of now"] == rec["scenes"]
    with np.load(out) as f, np.load(whole) as w:
        assert bool(f["front_only"]) and not bool(w["front_only"]) and (f["where"] == -1).all() and not len(f["tars"]) and not len(f["pic_off"])
        assert w["rear_ok"].any() and all(np.array_equal(f[k], w[k]) for k in ("token", "rear_box", "rear_ok", "rear_kind", "rear_cut"))
    a = A.Around(f"{whole},{out}", np.array(["t_now"]), "cpu")
    assert (a.where >= 0).all()                                                        # a scene in both lists keeps its side pictures
    for t, k in ((tars, True), ("", False)):
        with pytest.raises(SystemExit, match="front pictures only"):
            A.make_list(pack, t, out, logs=logs, front_only=k)


def test_a_picture_missing_in_an_archive_that_is_there(tmp_path):
    pack, tars, logs = recording(str(tmp_path), drop=("B0",))                         # FAULT: the archive says nothing is broken, yet the rear pictures are not in it
    with pytest.raises(SystemExit, match="ZZREFUSE_around_incomplete"):
        A.make_list(pack, tars, str(tmp_path / "l.npz"), logs=logs)
    rec = A.make_list(pack, tars, str(tmp_path / "l.npz"), partial=True, logs=logs)
    assert rec["missing per camera"] == {"L0": 0, "R0": 0, "L1": 0, "R1": 0, "B0": 2}


def seen(box, ok, y) -> list:
    """The times (positions in ``T_BOX``) at which the road user at side place ``y`` is in a set."""
    return [h for h in range(len(D2.T_BOX)) if np.any(ok[:, h] & (np.abs(box[:, h, 1].astype(float) - y) < 0.05))]


def both_sets(tmp, **kw):
    pack, tars, logs = recording(tmp, **kw)
    A.make_list(pack, tars, os.path.join(tmp, "l.npz"), logs=logs)
    D2._L.clear()
    front = D2.boxes("rec", "t_now", logs)
    with np.load(os.path.join(tmp, "l.npz")) as z:
        rear = {k: z[k] for k in ("rear_box", "rear_ok", "rear_kind", "rear_cut")}
    return front, rear, logs


def test_the_rear_set_is_the_complement_of_the_pack(tmp_path, monkeypatch):
    def overlap(front, rear):
        return [y for _, f in TRACKS.values() for y in [f(0)[1]] if set(seen(front["box"], front["box_ok"], y)) & set(seen(rear["rear_box"][0], rear["rear_ok"][0], y))]
    front, rear, _ = both_sets(str(tmp_path / "a"))
    B, O = rear["rear_box"][0], rear["rear_ok"][0]
    early, late = [h for h, j in enumerate(D2.T_BOX) if j <= 5], [h for h, j in enumerate(D2.T_BOX) if j > 5]
    every = list(range(len(D2.T_BOX)))
    assert seen(B, O, 3.0) == early and seen(front["box"], front["box_ok"], 3.0) == late
    assert seen(B, O, -5.0) == every and seen(front["box"], front["box_ok"], -5.0) == []
    assert seen(B, O, 8.0) == [0, 1] and seen(front["box"], front["box_ok"], 8.0) == []
    assert seen(B, O, 31.0) == [] and seen(front["box"], front["box_ok"], 31.0) == [] and seen(B, O, 0.0) == [] and seen(front["box"], front["box_ok"], 29.5) == every
    assert overlap(front, rear) == []
    kind = {round(float(B[q][O[q]][0, 1])): int(rear["rear_kind"][0, q]) for q in range(A.REAR_A) if O[q].any()}
    assert kind == {3: 0, -5: 1, 8: 2}
    q = [q for q in range(A.REAR_A) if O[q].any() and abs(float(B[q][O[q]][0, 1]) - 3) < 0.05][0]
    assert np.allclose(B[q, 0].astype(float), [-20.0, 3.0, 0.2, 4.5, 2.0], atol=0.01) and (B[q][~O[q]] == 0).all()
    monkeypatch.setattr(A, "REAR_X", (-45.0, -10.0))                                  # FAULT: the rear window reaches into the pack's
    assert overlap(*both_sets(str(tmp_path / "b"))[:2]) == [3.0]


def test_the_packs_window_gives_boxes_bit_for_bit(tmp_path, monkeypatch):
    _, _, logs = recording(str(tmp_path), psi=0.7, turn=0.03)
    with open(os.path.join(logs, "rec.pkl"), "rb") as h:
        fr = pickle.load(h)
    D2._L.clear()
    want = D2.boxes("rec", "t_now", logs)
    tab = A.D.log_table("rec", logs)

    def same():
        got = A.road_users(fr, tab, 1, A.in_pack, D2.A_MAX)
        return all(np.array_equal(got[k], want[k]) for k in ("box", "box_ok", "kind", "box_t")) and got["box_cut"] == int(want["box_cut"])
    assert same() and want["box_ok"].any()
    monkeypatch.setattr(A, "ROAD_Y", 29.0)                                            # FAULT: one metre narrower
    assert not same()


def test_no_room_cuts_the_farthest_and_counts_them(tmp_path, monkeypatch):
    pack, tars, logs = recording(str(tmp_path))
    rec = A.make_list(pack, tars, str(tmp_path / "l.npz"), logs=logs)
    assert rec["road users behind kept"] == 3 and rec["road users behind cut"] == 0
    monkeypatch.setattr(A, "REAR_A", 1)                                               # FAULT: room for one
    rec = A.make_list(pack, tars, str(tmp_path / "m.npz"), logs=logs)
    with np.load(tmp_path / "m.npz") as z:
        assert z["rear_box"].shape == (1, 1, len(D2.T_BOX), 5) and z["rear_cut"].tolist() == [2] and abs(float(z["rear_box"][0, 0, 0, 1]) - 3.0) < 0.05
    assert rec["road users behind cut"] == 2 and rec["share of road users behind cut"] == round(2 / 3, 6)


def test_times_that_are_not_the_packs_are_refused(tmp_path):
    pack, tars, logs = recording(str(tmp_path))
    with np.load(pack) as z:
        d = dict(z)
    d["box_t"][0, 3] = False                                                          # FAULT: the pack says the recording had stopped
    np.savez(pack, **d)
    with pytest.raises(SystemExit, match="ZZREFUSE_rear"):
        A.make_list(pack, tars, str(tmp_path / "l.npz"), logs=logs)


def test_the_file_is_the_same_with_one_and_with_three_processes(tmp_path):
    pack, tars, logs = recording(str(tmp_path), names=("rec", "rec2", "rec3", "rec4"))
    read = lambda p: open(p, "rb").read()
    for jobs in (1, 3):
        A.make_list(pack, tars, str(tmp_path / ("l%d.npz" % jobs)), logs=logs, jobs=jobs)
    assert read(tmp_path / "l1.npz") == read(tmp_path / "l3.npz")
    with np.load(pack) as z:
        np.savez(pack, **{k: v[::-1] for k, v in z.items()})                          # FAULT: the scenes in another order
    A.make_list(pack, tars, str(tmp_path / "r.npz"), logs=logs, jobs=3)
    assert read(tmp_path / "r.npz") != read(tmp_path / "l1.npz")


def test_around_gives_the_rear_set_of_the_rows_asked(tmp_path):
    pack, tars, logs = recording(str(tmp_path), names=("rec", "rec2"))
    A.make_list(pack, tars, str(tmp_path / "l.npz"), logs=logs)
    a = A.Around(str(tmp_path / "l.npz"), np.array(["rec2_t_now", "t_now"]), "cpu")    # tokens in another order than the list
    r = a.rear(torch.tensor([1, 0, 1]))
    with np.load(tmp_path / "l.npz") as z:
        B, O, K = z["rear_box"], z["rear_ok"], z["rear_kind"]
    assert r["box"].dtype == torch.float32 and r["box_ok"].dtype == torch.bool and r["kind"].dtype == torch.int8 and r["box"].shape == (3, A.REAR_A, len(D2.T_BOX), 5)
    for k, i in enumerate((0, 1, 0)):
        assert np.array_equal(r["box"][k].numpy(), B[i].astype(np.float32)) and np.array_equal(r["box_ok"][k].numpy(), O[i]) and np.array_equal(r["kind"][k].numpy(), K[i])
    assert np.array_equal(a.rear(np.array([0]))["box"][0].numpy(), B[1].astype(np.float32))
    assert not torch.equal(a.rear([0])["box"], a.rear([1])["box"])                     # FAULT: the other scene's road users are not these
    with pytest.raises(SystemExit, match="ZZREFUSE_around"):
        a.rear([2])


def direct(fr, row, t) -> tuple[np.ndarray, int]:
    """Road users per time straight from the recording, -45 < x < 100 and |y| < 30 in the frame of t0, by complex numbers; and how many of them the pack's window holds at any time."""
    def pose(f):
        w, x, y, z = f["ego2global_rotation"]
        return complex(*f["ego2global_translation"][:2]), math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    p0, a0 = pose(fr[row[t]])
    per, front = np.zeros(len(D2.T_BOX), int), set()
    for h, j in enumerate(D2.T_BOX):
        k = row[t] + j
        if k >= len(fr) or abs((fr[k]["timestamp"] - fr[row[t]]["timestamp"]) / 1e6 - 0.5 * j) > 0.06:
            continue
        p, a = pose(fr[k])
        here = {}
        for b, name in zip(np.asarray(fr[k]["anns"]["gt_boxes"], float).reshape(-1, 7), fr[k]["anns"]["track_tokens"]):
            q = (p + complex(b[0], b[1]) * complex(math.cos(a), math.sin(a)) - p0) * complex(math.cos(a0), -math.sin(a0))
            if -45 < q.real < 100 and abs(q.imag) < 30:
                here[str(name)] = q.real
        per[h] = len(here)
        front |= {n for n, x in here.items() if x > -12}
    return per, len(front)


REAL_N = 60
REAL, PACKS = "/home/nvidia/hact/open/around", ["/home/nvidia/hact/work2/pack2_%s.npz" % q for q in ("d", "train", "x")]


@pytest.mark.skipif(not (glob.glob(REAL + "/*.json") and all(os.path.exists(p) for p in PACKS) and os.path.isdir(A.LOGS)), reason="the side pictures of the Thor are not here")
def test_real_archives(tmp_path):
    here = set()
    for j in glob.glob(REAL + "/*.json"):
        here |= set(json.load(open(j, encoding="utf-8"))["recordings"])
    rows, token = [], None
    for pack in PACKS:
        with np.load(pack) as z:
            rows = [i for i, g in enumerate(z["log"].tolist()) if g in here][:4]
            if rows:
                token = z["token"][rows]
                np.savez(tmp_path / "p.npz", token=token, log=z["log"][rows], box_t=z["box_t"][rows])
                break
    if token is None:
        pytest.skip("no scene of a pack lies in the archives that are there")
    rec = A.make_list(str(tmp_path / "p.npz"), REAL, str(tmp_path / "l.npz"), partial=True)
    assert rec["pictures found"] > 0
    a = A.Around(str(tmp_path / "l.npz"), token, "cpu")
    for k, c in enumerate(A.CAMS):
        i = [int(x) for x in a.where[:, 1, k] if x >= 0]
        assert i
        t, ok = a.tiles(k, torch.stack([a.picture(x) for x in i]), torch.tensor(i))
        w = A.WIDE[c]
        assert ok[:, A.ROWS[0]:A.ROWS[0] + A.ROWS[1], 32 - w // 2:32 + w // 2].float().mean() > 0.8 and t.float().mean() > 5      # FAULT: an empty or black tile


@pytest.mark.skipif(not (all(os.path.exists(p) for p in PACKS) and os.path.isdir(A.LOGS)), reason="the packs of the Thor are not here")
def test_real_pack_plus_rear_is_the_direct_count(tmp_path):
    parts = []
    for p in PACKS[:2]:
        with np.load(p) as z:
            rows = list(range(0, len(z["token"]), len(z["token"]) // (REAL_N // 2)))[:REAL_N // 2]
            parts.append({k: z[k][rows] for k in ("token", "log", "box", "box_ok", "kind", "box_t", "box_cut")})
    P = {k: np.concatenate([x[k] for x in parts]) for k in parts[0]}
    np.savez(tmp_path / "p.npz", **P)
    A.make_list(str(tmp_path / "p.npz"), str(tmp_path), str(tmp_path / "l.npz"), partial=True)     # no archives needed for road users
    with np.load(tmp_path / "l.npz") as z:
        ok, cut = z["rear_ok"], z["rear_cut"]
    exact = more = 0
    for i, (t, g) in enumerate(zip(P["token"].tolist(), P["log"].tolist())):
        with open(os.path.join(A.LOGS, g + ".pkl"), "rb") as h:
            fr = pickle.load(h)
        row = {f["token"]: k for k, f in enumerate(fr)}
        per, n_front = direct(fr, row, t)
        got = P["box_ok"][i].sum(0) + ok[i].sum(0)
        assert n_front == int(P["box_ok"][i].any(1).sum()) + int(P["box_cut"][i])
        if not P["box_cut"][i] and not cut[i]:
            assert np.array_equal(got, per), (t, got, per)
            exact += 1
        else:
            assert (got <= per).all()
        more += int(not np.array_equal(P["box_ok"][i].sum(0), per))
    assert exact >= REAL_N // 2 and more > 0                                          # FAULT: the pack alone is not the direct count


def test_the_launch_check_reads_time_camera_bytes_and_road_users_off_the_recording(tmp_path):
    """Red with (FAULT): every entry of ``hact2_gate.SIDE_FAULTS``, a list of another pack, and a picture of 0.5 s before that is 0.7 s old."""
    import hact2_gate as G
    pack, tars, logs = recording(str(tmp_path), names=("rec", "two"))
    out = str(tmp_path / "list.npz")
    A.make_list(pack, tars, out, logs=logs)
    assert G.check_side(out, pack, logs) == []
    said = {k: G.check_side(out, pack, logs, change=f) for k, f in G.SIDE_FAULTS.items()}
    assert len(said) == 4 and all(said.values()), said
    assert any("not L" in x or "not R" in x for x in said["side pictures: left as right"]) and any("another picture" in x for x in said["side pictures: the bytes of another picture"])
    assert said["road users behind as if they stood ahead"] == ["the road users behind are not the recording's"]
    other = str(tmp_path / "other.npz")
    with np.load(pack) as z:
        np.savez(other, **{**{k: z[k] for k in z.files}, "token": z["token"][::-1]})
    assert any("not that of the pack" in x for x in G.check_side(out, other, logs))
    f = os.path.join(logs, "rec.pkl")
    with open(f, "rb") as h:
        q = pickle.load(h)
    q[0]["timestamp"] -= 200000
    with open(f, "wb") as h:
        pickle.dump(q, h)
    assert any("0.5 s before" in x for x in G.check_side(out, pack, logs))
