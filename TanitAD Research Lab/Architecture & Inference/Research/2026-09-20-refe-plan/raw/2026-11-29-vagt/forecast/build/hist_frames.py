"""B-F1 (PREREG_VAGT_FORECAST.md sec 2, 4, 6, 13): the three-frame history loader.

For a (log, token) it returns the three SLOTS the forecast head reads, in FIXED order
    slot 0 = t0,   slot 1 = t0 - 0.5 s,   slot 2 = t0 - 1.0 s
each with its frame id (train/HC40: the frame-index key; navtest: per-camera (zip, basename) refs), its timestamp (when a DB exists), and its measured
ego pose, plus the ego motion (dx, dy, dyaw) of every slot RELATIVE TO t0 (t0 ego frame, x forward, y left; same convention as agentlab label_lib.to_ego).

PREDECESSOR RULES (verbatim from probe/pred_probe10.py and probe/pred_probe_vagtpool.py, which this module must reproduce, see `HF_POOL_KEYS.txt`):
  * DB logs     : the predecessor of token t at offset d in {0.5 s, 1.0 s} is the frame-index KEY whose lidar_pc timestamp is nearest to ts[t] - d, accepted
                  iff within 60 ms (60,000 us, inclusive).  Ego pose: lidar_pc.ego_pose_token -> ego_pose (the DB).
  * no-DB logs  : the OpenScene pickle order (F:/vdactrk_frames/_fetch/meta/<log>.json key order, a 2 Hz sequence, verified in PRED_FRAMES_PROBE.md s1):
                  t0 - 0.5 s = the previous token, t0 - 1.0 s = the one before; accepted iff that token is a frame-index key.
                  NO timestamps exist locally for these logs (the pickle is streamed, not stored).  Ego pose: not in the local meta JSON, so it comes from the
                  agent label stores' logged ego future (DB store, else the HC40 pickle store) (`ego_fut`, label_lib.build_token: the logged ego pose at +0.5 s steps in the token's own ego frame):
                  the pose of t0 in the predecessor's frame is ego_fut[pred][k-1] (k = 1 for -0.5 s, 2 for -1.0 s), inverted.  `ego_source` records which route.
  * navtest     : tokens_prev.json (t0 - 0.5 s) and run10/tokens_prev10.json.gz (t0 - 1.0 s): {"log/token": [[zip_kind, basename] x 4 cams]}; the frame bytes
                  live in the shared / navtest_prev / navtest_prev10 zips.  A slot is MISSING iff any of its 4 files is absent from its zip (the 12 unreleased
                  OpenScene keyframes).  Ego pose: the nuPlan DB ego_pose of the chosen CAM_F0 image (image.ego_pose_token); t0: lidar_pc.ego_pose_token.

MISSING HISTORY (card sec 4): a token that lacks a history frame (or its pose) gets `status == "MISSING"` with an explicit `Missing` marker in the slot; nothing is
substituted, repeated or interpolated.  `load_history` RAISES `MissingHistory` for it.  The card's fallback (the parent single-frame head) is the DUMP's job (B-F4), keyed
off `record.status`.

`mode="repeat"` (HF-REP, sec 3): both history slots carry the t0 image tensor, bit for bit; the ego poses are the TRUE ones.

Read-only on every input; writes nothing except through the CLI `--write-pool-keys`.
"""
from __future__ import annotations

import dataclasses
import gzip
import json
import math
import os
import sqlite3
import sys
import zipfile
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
_PARENT = str(Path(__file__).resolve().parents[2] / "build")      # vagt/build, imported READ-ONLY (vagt_labels)
if _PARENT not in sys.path:
    sys.path.insert(0, _PARENT)

A = "E:/Projects/TanitAD-artifacts"
OFFSETS_US = (0, 500_000, 1_000_000)           # slot s is the frame at ts(t0) - OFFSETS_US[s]
SLOT_NAMES = ("t0", "t0-0.5s", "t0-1.0s")
TOL_US = 60_000                                # train/HC40 acceptance and the CTRL-FRAME bound (card sec 6)
NAVTEST_PAIR_TOL_US = 120_000                  # the navtest extractors' own pairing tolerance (extract_nt_prev.py MAX_DT_US)
CAMS = ("CAM_F0", "CAM_L0", "CAM_R0", "CAM_B0")

FRAME_INDEX = "F:/vdactrk_meta/frame_index_564.json"
NODB_LIST = "F:/vdactrk_frames/_fetch/logs_nodb.txt"
NODB_META = "F:/vdactrk_frames/_fetch/meta"
HC40_LOGS = f"{A}/vdactrk/build/b1/raw/2026-11-28-vdactrk/HC40.txt"
POOL50_LOGS = f"{A}/vdactrk/POOL50_logs.txt"
DB_ROOT = "E:/Projects/TanitAD/data/nuplan/nuplan-v1.1/splits"
NAVTEST_JOB = "F:/vdactrk_run/plan/job_navtest.json"
NAVTEST_MAP05 = "F:/vagt_run/forecast_frames/navtest_prev/tokens_prev.json"
NAVTEST_MAP10 = f"{A}/vagt/forecast/run10/tokens_prev10.json.gz"
NAVTEST_ZIPS = {"shared": "E:/Projects/TanitAD/data/refe_navtest/frames", "prev": "F:/vagt_run/forecast_frames/navtest_prev",
                "navtest_prev": "F:/vagt_run/forecast_frames/navtest_prev", "prev10": "F:/vagt_run/forecast_frames/navtest_prev10"}
NAVTEST_LOG_TOKENS_PROBE_N = 12                # tokens MISSING a history frame (NTPREV10_RESULT.md)


# ------------------------------------------------------------------------------------------------ small types
@dataclasses.dataclass(frozen=True)
class Missing:
    """explicit marker: this slot has no real frame.  Never a substitute."""
    slot: int
    reason: str
    kind: str = "frame"             # "frame": the frame is not on disk by the probe's rule; "timegap": the probe's pickle-order rule names a frame, but the log's own
                                    # logged ego future says the previous pickle frame is NOT 0.5 s / 1.0 s before t0 (scene boundary) -> no real history pose

    def __repr__(self):
        return f"MISSING[{SLOT_NAMES[self.slot]}: {self.reason}]"


class MissingHistory(RuntimeError):
    """raised when a MISSING record is asked for tensors."""


@dataclasses.dataclass(frozen=True)
class FrameSlot:
    slot: int                       # 0, 1, 2
    log: str
    key: str                        # train/HC40: the frame-index key (token) of THIS frame; navtest: the t0 token for slot 0, "" for history slots
    target_us: int | None           # ts(t0) - OFFSETS_US[slot] (None when the log has no timestamps)
    ts_us: tuple | None             # per camera image timestamps (navtest) / (lidar_pc ts,) (train DB) / None (no-DB)
    pose: tuple | None              # (x, y, yaw) global, the frame's own logged ego pose; None when unavailable
    refs: tuple = ()                # navtest only: ((zip_kind, zip_path, basename) x 4 cams)
    seq_pos: int | None = None      # no-DB logs: position of this frame in the OpenScene pickle order (slot s must be seq_pos[0] - s)

    def max_dt_us(self):
        if self.ts_us is None or self.target_us is None:
            return None
        return max(abs(int(t) - int(self.target_us)) for t in self.ts_us)


@dataclasses.dataclass(frozen=True)
class HistRecord:
    log: str
    token: str
    population: str                 # "train" | "navtest"
    slots: tuple                    # 3 entries, FrameSlot or Missing
    ego: tuple | None               # ((dx,dy,dyaw) x 3) relative to t0, slot 0 = (0,0,0); None unless READY
    ego_source: str                 # "db_ego_pose" | "label_ego_fut" | "n/a"
    order_ok: bool | None = None    # no-DB logs: position gap of the pickle order is exactly 1 / 2

    @property
    def missing(self) -> tuple:
        return tuple(s.slot for s in self.slots if isinstance(s, Missing))

    @property
    def frames_ready_probe_rule(self) -> bool:
        """the probe's definition of three-frame-ready (pred_probe_vagtpool.py): no history slot is Missing for a FRAME reason (a 'timegap' slot still counts)."""
        return all(not isinstance(s, Missing) or s.kind == "timegap" for s in self.slots)

    @property
    def status(self) -> str:
        return "READY" if not self.missing and self.ego is not None else "MISSING"

    def ego_array(self) -> np.ndarray:
        if self.status != "READY":
            raise MissingHistory(f"{self.log}/{self.token}: {self.slots}")
        return np.asarray(self.ego, np.float32)

    def frame_ids(self) -> tuple:
        """the (log, key) of each slot (train) -- the arguments of the frame reader's load(); MISSING raises."""
        if self.status != "READY":
            raise MissingHistory(f"{self.log}/{self.token}: {self.slots}")
        return tuple((s.log, s.key) for s in self.slots)


# ------------------------------------------------------------------------------------------------ geometry
def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def yaw_from_quat(qw, qx, qy, qz) -> float:
    return math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))


def relative_pose(p0, ph) -> tuple:
    """pose `ph` = (x, y, yaw) global, expressed in the ego frame of `p0` (x forward, y left): (dx, dy, dyaw).  label_lib.to_ego's convention."""
    c, s = math.cos(p0[2]), math.sin(p0[2])
    dx, dy = ph[0] - p0[0], ph[1] - p0[1]
    return (c * dx + s * dy, -s * dx + c * dy, _wrap(ph[2] - p0[2]))


def invert_rel(r) -> tuple:
    """r = pose of B in A's frame  ->  pose of A in B's frame."""
    c, s = math.cos(r[2]), math.sin(r[2])
    return (-(c * r[0] + s * r[1]), -(-s * r[0] + c * r[1]), _wrap(-r[2]))


# ------------------------------------------------------------------------------------------------ shared readers
def _read_list(path):
    return {x.strip() for x in open(path, encoding="utf-8") if x.strip()}


def db_path(log: str, root: str = DB_ROOT):
    for sub in ("", "trainval", "test", "mini"):
        p = os.path.join(root, sub, f"{log}.db")
        if os.path.exists(p):
            return p
    return None


def _connect(path):
    return sqlite3.connect(f"file:{path}?mode=ro", uri=True)


def read_pool_logs():
    """sorted((POOL50 - HC40) & label-store logs): VAGT's own training logs (pred_probe_vagtpool.py)."""
    import vagt_labels as VL
    return sorted((_read_list(POOL50_LOGS) - _read_list(HC40_LOGS)) & set(VL.list_logs()))


# ------------------------------------------------------------------------------------------------ train / HC40
class _DbLog:
    def __init__(self, log, keys):
        c = _connect(db_path(log))
        rows = c.execute("SELECT lower(hex(l.token)), l.timestamp, e.x, e.y, e.qw, e.qx, e.qy, e.qz FROM lidar_pc l JOIN ego_pose e ON e.token = l.ego_pose_token").fetchall()
        c.close()
        self.ts = {r[0]: int(r[1]) for r in rows}
        self.pose = {r[0]: (float(r[2]), float(r[3]), yaw_from_quat(*map(float, r[4:8]))) for r in rows}
        ks = sorted(keys, key=lambda k: self.ts[k])
        self.kt = np.array([self.ts[k] for k in ks], np.int64)
        self.kk = ks

    def nearest_key(self, want_us):
        """the key whose timestamp is nearest to want_us, accepted iff within TOL_US (pred_probe10.near)."""
        j = int(np.searchsorted(self.kt, want_us))
        best = None
        for i in (j - 1, j):
            if 0 <= i < self.kt.size:
                d = abs(int(self.kt[i]) - int(want_us))
                if best is None or d < best[0]:
                    best = (d, i)
        if best is None or best[0] > TOL_US:
            return None
        return self.kk[best[1]]


class TrainHistIndex:
    """history of VAGT-pool and HC40 keys.  Lazy per log; every record is a pure function of (log, token)."""

    def __init__(self, frame_index=FRAME_INDEX, nodb_list=NODB_LIST, nodb_meta=NODB_META, db_root=DB_ROOT, label_stores=None):
        self.idx = json.load(open(frame_index, encoding="utf-8"))["logs"]
        self.nodb = _read_list(nodb_list)
        self.nodb_meta, self.db_root = nodb_meta, db_root
        self._db, self._order, self._pos, self._ego = {}, {}, {}, {}
        self.label_stores = list(label_stores) if label_stores else [os.environ.get("VAGT_LABEL_STORE") or f"{A}/agentlab/label_store", f"{A}/agentlab/hc40/label_store"]
        import vagt_labels as VL
        self.VL = VL

    # ---- per-log caches
    def _dblog(self, log):
        d = self._db.get(log)
        if d is None:
            d = self._db[log] = _DbLog(log, self.idx.get(log, {}).keys())
        return d

    def _meta_order(self, log):
        o = self._order.get(log)
        if o is None:
            o = self._order[log] = list(json.load(open(f"{self.nodb_meta}/{log}.json", encoding="utf-8")).keys())
            self._pos[log] = {k: i for i, k in enumerate(o)}
        return o

    def has_db(self, log):
        return log not in self.nodb and db_path(log, self.db_root) is not None

    def _ego_store(self, log):
        """(tokens, ego_fut, ego_fmask) of one log from the agent label stores, tried in order: the DB store (252 logs) then the HC40 pickle store (27 no-DB logs,
        whose ego poses are the OpenScene pickle's own ego2global: agentlab/hc40/hc40_lib.py).  Only these three arrays are read."""
        z = self._ego.get(log)
        if z is None:
            z = False
            for d in self.label_stores:
                p = Path(d) / f"{log}.npz"
                if p.exists():
                    with np.load(p) as f:
                        z = (f["tokens"], f["ego_fut"], f["ego_fmask"])
                    break
            self._ego[log] = z
        return z or None

    def _label_ego_fut(self, log, token):
        z = self._ego_store(log)
        if z is None:
            return None
        hit = np.nonzero(z[0] == token)[0]
        if hit.size != 1:
            return None
        return z[1][int(hit[0])], z[2][int(hit[0])]

    # ---- the record
    def resolve(self, log: str, token: str, mode: str = "true") -> HistRecord:
        if mode not in ("true", "repeat"):
            raise ValueError(f"mode {mode!r} not in ('true', 'repeat')")
        rec = self._resolve_true(log, token)
        if mode == "true" or rec.status != "READY":
            return rec
        # repeat: slots 1 and 2 reference the t0 frame; ego poses stay the TRUE ones (HF-REP differs from HF-s0 in the history CONTENT only)
        s0 = rec.slots[0]
        rep = tuple(dataclasses.replace(s0, slot=i) for i in (1, 2))
        return dataclasses.replace(rec, slots=(s0,) + rep)

    def _resolve_true(self, log, token) -> HistRecord:
        # t0 need NOT be a frame-index key (HC40 calibration tokens are not: their t0 frames come from the HC40 frame store; the probe never required it either);
        # only the HISTORY frames must be frame-index keys.  A token the DB / pickle order does not know is MISSING.
        keys = self.idx.get(log, {})
        if log in self.nodb:
            return self._resolve_nodb(log, token, keys)
        if log not in self.idx and db_path(log, self.db_root) is None:
            return HistRecord(log, token, "train", tuple(Missing(s, "log unknown") for s in (0, 1, 2)), None, "n/a")
        if token not in self._dblog(log).ts:
            return HistRecord(log, token, "train", tuple(Missing(s, "token not in the DB") for s in (0, 1, 2)), None, "n/a")
        return self._resolve_db(log, token)

    def _resolve_db(self, log, token):
        d = self._dblog(log)
        t0 = d.ts[token]
        slots = [FrameSlot(0, log, token, t0, (t0,), d.pose[token])]
        for s in (1, 2):
            want = t0 - OFFSETS_US[s]
            k = d.nearest_key(want)
            if k is None:
                slots.append(Missing(s, f"no frame-index key within {TOL_US // 1000} ms of t0 - {OFFSETS_US[s] / 1e6:g} s"))
            else:
                slots.append(FrameSlot(s, log, k, want, (d.ts[k],), d.pose[k]))
        return self._finish(log, token, slots, "db_ego_pose", None)

    def _resolve_nodb(self, log, token, keys):
        order = self._meta_order(log)
        pos = self._pos[log]
        if token not in pos:
            return HistRecord(log, token, "train", tuple(Missing(s, "token not in the pickle order") for s in (0, 1, 2)), None, "n/a")
        i = pos[token]
        slots = [FrameSlot(0, log, token, None, None, None, seq_pos=i)]
        order_ok = True
        for s in (1, 2):
            j = i - s
            if j < 0 or order[j] not in keys:
                slots.append(Missing(s, "predecessor is not a frame-index key" if j >= 0 else "no predecessor in the log"))
            else:
                slots.append(FrameSlot(s, log, order[j], None, None, None, seq_pos=j))
        ego = [(0.0, 0.0, 0.0)]
        for s in (1, 2):
            sl = slots[s]
            if isinstance(sl, Missing):
                ego.append(None)
                continue
            r = self._label_ego_fut(log, sl.key)
            if r is None or not bool(r[1][s - 1]):
                slots[s] = Missing(s, "predecessor's logged ego future at +%g s is absent (time gap in the pickle order)" % (0.5 * s), "timegap")
                ego.append(None)
                continue
            ego.append(invert_rel(tuple(float(v) for v in r[0][s - 1])))
        if any(e is None for e in ego):
            return HistRecord(log, token, "train", tuple(slots), None, "label_ego_fut", order_ok)
        return HistRecord(log, token, "train", tuple(slots), tuple(ego), "label_ego_fut", order_ok)

    def _finish(self, log, token, slots, src, order_ok):
        if any(isinstance(s, Missing) for s in slots):
            return HistRecord(log, token, "train", tuple(slots), None, src, order_ok)
        p0 = slots[0].pose
        ego = tuple(relative_pose(p0, s.pose) for s in slots)
        return HistRecord(log, token, "train", tuple(slots), ego, src, order_ok)


# ------------------------------------------------------------------------------------------------ navtest
class _NavLog:
    def __init__(self, log, db):
        c = _connect(db)
        self.lidar = {r[0]: (int(r[1]), (float(r[2]), float(r[3]), yaw_from_quat(*map(float, r[4:8]))))
                      for r in c.execute("SELECT lower(hex(l.token)), l.timestamp, e.x, e.y, e.qw, e.qx, e.qy, e.qz FROM lidar_pc l JOIN ego_pose e ON e.token = l.ego_pose_token")}
        self.img = {}                                   # basename -> (channel, ts, pose)
        self.cam = {}
        for ch in CAMS:
            tok = c.execute("SELECT token FROM camera WHERE channel=?", (ch,)).fetchone()[0]
            rs = c.execute("SELECT i.timestamp, i.filename_jpg, e.x, e.y, e.qw, e.qx, e.qy, e.qz FROM image i JOIN ego_pose e ON e.token = i.ego_pose_token "
                           "WHERE i.camera_token=? ORDER BY i.timestamp", (tok,)).fetchall()
            a = np.array([r[0] for r in rs], np.int64)
            names = [os.path.basename(r[1]) for r in rs]
            self.cam[ch] = (a, names)
            for r, b in zip(rs, names):
                self.img[b] = (ch, int(r[0]), (float(r[2]), float(r[3]), yaw_from_quat(*map(float, r[4:8]))))
        c.close()

    def nearest_images(self, want_us):
        """per camera the basename nearest to want_us, or None when any camera is farther than 120 ms (extract_nt_prev.plan's rule)."""
        out = []
        for ch in CAMS:
            a, nm = self.cam[ch]
            j = int(np.argmin(np.abs(a - want_us)))
            if abs(int(a[j]) - int(want_us)) > NAVTEST_PAIR_TOL_US:
                return None
            out.append(nm[j])
        return out


class NavtestHistIndex:
    def __init__(self, job=NAVTEST_JOB, map05=NAVTEST_MAP05, map10=NAVTEST_MAP10, zips=None):
        self.job = json.load(open(job, encoding="utf-8"))
        self.dbs = {L["log"]: L["db"] for L in self.job["logs"]}
        self.m05 = json.load(open(map05, encoding="utf-8"))
        self.m10 = json.load(gzip.open(map10, "rt", encoding="utf-8")) if str(map10).endswith(".gz") else json.load(open(map10, encoding="utf-8"))
        self.zips = dict(NAVTEST_ZIPS if zips is None else zips)
        self._log, self._names = {}, {}

    def tokens(self):
        return [(L["log"], t) for L in self.job["logs"] for t in L["tokens"]]

    def _nl(self, log):
        n = self._log.get(log)
        if n is None:
            n = self._log[log] = _NavLog(log, self.dbs[log])
        return n

    def _zip_has(self, kind, log, ch, base):
        k = (kind, log, ch)
        s = self._names.get(k)
        if s is None:
            p = f"{self.zips[kind]}/{log}_{ch}.zip"
            s = self._names[k] = {os.path.basename(x) for x in zipfile.ZipFile(p).namelist()} if os.path.exists(p) else set()
        return base in s

    def _refs(self, log, row):
        return tuple((kind, f"{self.zips[kind]}/{log}_{ch}.zip", base) for ch, (kind, base) in zip(CAMS, row))

    def _slot(self, nl, log, s, row, target_us):
        refs = self._refs(log, row)
        absent = [f"{ch}:{b}" for ch, (kind, zp, b) in zip(CAMS, refs) if not self._zip_has(kind, log, ch, b)]
        if absent:
            return Missing(s, f"{len(absent)} of 4 files absent from the zips ({absent[0]}...)")
        infos = [nl.img.get(b) for _, _, b in refs]
        if any(i is None for i in infos):
            return Missing(s, "image not in the DB")
        f0 = infos[0]                                       # CAM_F0
        return FrameSlot(s, log, "", target_us, tuple(i[1] for i in infos), f0[2], refs)

    def check_plan(self, rec: HistRecord) -> dict:
        """CTRL-FRAME's 'every slot's image is the planned (log, token, camera)': the record's refs equal the rows of tokens_prev.json / tokens_prev10.json
        (read independently of resolve()), camera by camera."""
        if rec.status != "READY":
            return {"ok": True, "status": "MISSING", "problems": []}
        key, pr = f"{rec.log}/{rec.token}", []
        for s, m in ((1, self.m05), (2, self.m10)):
            want = [(k, f"{self.zips[k]}/{rec.log}_{ch}.zip", b) for ch, (k, b) in zip(CAMS, m[key])]
            if tuple(want) != tuple(rec.slots[s].refs) and not (rec.slots[1].refs == rec.slots[0].refs == rec.slots[2].refs):
                pr.append(f"slot {s} refs differ from the plan row")
        return {"ok": not pr, "status": "READY", "problems": pr}

    def resolve(self, log: str, token: str, mode: str = "true") -> HistRecord:
        if mode not in ("true", "repeat"):
            raise ValueError(f"mode {mode!r} not in ('true', 'repeat')")
        nl = self._nl(log)
        t0, p0 = nl.lidar[token]
        key = f"{log}/{token}"
        r0 = nl.nearest_images(t0)
        slots = [self._slot(nl, log, 0, [["shared", b] for b in r0], t0) if r0 else Missing(0, "no t0 image within 120 ms")]
        for s, m in ((1, self.m05), (2, self.m10)):
            row = m.get(key)
            slots.append(self._slot(nl, log, s, row, t0 - OFFSETS_US[s]) if row else Missing(s, "token not in the predecessor map"))
        if any(isinstance(x, Missing) for x in slots):
            return HistRecord(log, token, "navtest", tuple(slots), None, "db_ego_pose")
        # slot 0's pose is the TOKEN's own (lidar_pc) ego pose; history poses are their own CAM_F0 image's pose
        slots[0] = dataclasses.replace(slots[0], pose=p0)
        ego = tuple(relative_pose(p0, x.pose) for x in slots)
        rec = HistRecord(log, token, "navtest", tuple(slots), ego, "db_ego_pose")
        if mode == "repeat":
            rep = tuple(dataclasses.replace(slots[0], slot=i) for i in (1, 2))
            rec = dataclasses.replace(rec, slots=(slots[0],) + rep)
        return rec


# ------------------------------------------------------------------------------------------------ CTRL-FRAME
def check_frame_record(rec: HistRecord, tol_us: int = TOL_US) -> dict:
    """CTRL-FRAME (card sec 6) on ONE record.  Returns {"ok": bool, "problems": [...]}.  A MISSING record is not a failure: it is reported as such.
      * slot order: slot s is the frame planned for offset OFFSETS_US[s] (target_us), and slots 1/2 are not interchangeable;
      * every timestamp lies within tol_us of its slot's target (when timestamps exist: DB logs and navtest);
      * the ego pose in the record is the pose of THAT slot's frame (checked by the pose <-> ts pairing in the loader tests);
      * no history slot is the t0 frame."""
    if rec.status != "READY":
        return {"ok": True, "status": "MISSING", "problems": []}
    pr = []
    for s, sl in enumerate(rec.slots):
        if sl.slot != s:
            pr.append(f"slot {s} carries slot id {sl.slot}")
        if sl.target_us is not None:
            t0 = rec.slots[0].target_us
            if sl.target_us != t0 - OFFSETS_US[s]:
                pr.append(f"slot {s} target {sl.target_us} != t0 - {OFFSETS_US[s]}")
            d = sl.max_dt_us()
            if d is not None and d > tol_us:
                pr.append(f"slot {s} timestamp {d / 1000:.0f} ms from its target (> {tol_us / 1000:.0f} ms)")
    sp = [sl.seq_pos for sl in rec.slots]
    if all(p is not None for p in sp) and not (sp[0] == sp[1] == sp[2]):
        if sp != [sp[0], sp[0] - 1, sp[0] - 2]:
            pr.append(f"pickle-order positions {sp} are not (p, p-1, p-2)")
    if rec.population == "train":
        ids = [(sl.log, sl.key) for sl in rec.slots]
        if rec.slots[1].key == rec.slots[0].key or rec.slots[2].key == rec.slots[0].key or rec.slots[1].key == rec.slots[2].key:
            if not (rec.slots[1].key == rec.slots[0].key == rec.slots[2].key):      # all-equal = repeat mode, checked by CTRL-REP-ID
                pr.append(f"history slot repeats another slot: {ids}")
    else:
        refs = [sl.refs for sl in rec.slots]
        if refs[1] == refs[0] or refs[2] == refs[0] or refs[1] == refs[2]:
            if not (refs[1] == refs[0] == refs[2]):
                pr.append("history slot repeats another slot")
    ts = [sl.ts_us for sl in rec.slots]
    if all(t is not None for t in ts) and not (ts[0][0] > ts[1][0] > ts[2][0]) and not (ts[0] == ts[1] == ts[2]):
        pr.append(f"timestamps not strictly decreasing over slots 0,1,2: {[t[0] for t in ts]}")
    return {"ok": not pr, "status": "READY", "problems": pr}


def swap_history_slots(rec: HistRecord) -> HistRecord:
    """DELIBERATE REGRESSION for CTRL-FRAME: the -0.5 s and -1.0 s frames are delivered in each other's slot (content swapped; slot ids and planned targets stay as planned,
    which is what a buggy loader would do).  Every population's check must FAIL on it: DB/navtest by timestamp, no-DB by the pickle-order position."""
    s1, s2 = rec.slots[1], rec.slots[2]
    n1 = dataclasses.replace(s2, slot=1, target_us=s1.target_us)
    n2 = dataclasses.replace(s1, slot=2, target_us=s2.target_us)
    return dataclasses.replace(rec, slots=(rec.slots[0], n1, n2))


def check_repeat_identity(rec_true: HistRecord, rec_rep: HistRecord, imgs_rep=None, imgs_true=None) -> dict:
    """CTRL-REP-ID on records (and, when given, on the loaded tensors): in repeat mode both history slots reference the t0 frame and the ego poses are the true ones;
    tensors, if given, must be bit-for-bit equal to the t0 tensor."""
    pr = []
    s = rec_rep.slots
    if not (s[1].key == s[0].key == s[2].key and s[1].refs == s[0].refs == s[2].refs and s[1].pose == s[0].pose == s[2].pose and s[1].ts_us == s[0].ts_us == s[2].ts_us):
        pr.append("repeat slots do not all reference the t0 frame")
    if rec_rep.ego != rec_true.ego:
        pr.append("repeat-mode ego poses differ from the true ones")
    if imgs_rep is not None:
        import torch
        if not (torch.equal(imgs_rep[1], imgs_rep[0]) and torch.equal(imgs_rep[2], imgs_rep[0])):
            pr.append("repeat tensors are not bit-for-bit t0")
        if imgs_true is not None and not torch.equal(imgs_rep[0], imgs_true[0]):
            pr.append("repeat-mode t0 tensor differs from the true-mode t0 tensor")
    return {"ok": not pr, "problems": pr}


# ------------------------------------------------------------------------------------------------ tensors
def load_history(rec: HistRecord, load, mode: str = "true"):
    """-> (imgs [3, n_cam, 3, H, W] float tensor in slot order t0, -0.5 s, -1.0 s ; ego [3, 3] float32).
    `load(log, key) -> np.ndarray [n_cam, 3, H, W]` is the train frame reader's `load` (vdt_train.FrameReader / SynthFrames).  Train records only.
    MISSING raises MissingHistory (never a substitute).  mode "repeat": slots 1 and 2 are CLONES of the t0 tensor (bit for bit)."""
    import torch
    if rec.population != "train":
        raise NotImplementedError("navtest frames are zip refs (rec.slots[i].refs): the dump decodes them with C1's own reader")
    if rec.status != "READY":
        raise MissingHistory(f"{rec.log}/{rec.token}: {rec.slots}")
    if mode == "true":
        imgs = torch.stack([torch.from_numpy(np.ascontiguousarray(load(s.log, s.key))) for s in rec.slots])
    elif mode == "repeat":
        t0 = torch.from_numpy(np.ascontiguousarray(load(rec.slots[0].log, rec.slots[0].key)))
        imgs = torch.stack([t0, t0.clone(), t0.clone()])
    else:
        raise ValueError(f"mode {mode!r} not in ('true', 'repeat')")
    return imgs, torch.from_numpy(rec.ego_array())
