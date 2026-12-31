import sys
B = "E:/Projects/TanitAD-artifacts/vdactrk/build/b1/refe/"


def sub(p, pairs):
    s = open(B + p, encoding="utf-8", newline="").read()
    for a, b in pairs:
        assert a in s, a[:80]
        s = s.replace(a, b, 1)
    open(B + p, "w", encoding="utf-8", newline="").write(s)


sub("vdt_train.py", [
    ('''    ap.add_argument("--frames", required=True, help="<root>/<log>/<CAM>/<token>.jpg")''',
     '''    ap.add_argument("--frames", required=True, help="<root>/<log>/<CAM>/<hash>.jpg (the layout sh_fetch.py extracts the OpenScene archives into)")
    ap.add_argument("--db-root", required=True, help="nuPlan log DBs (<root>[/trainval|/test|/mini]/<log>.db): the token -> per-camera frame hash map (planner.FrameResolver's rule)")'''),
    ('''    frames: str
    calib: str''', '''    frames: str
    db_root: str
    calib: str'''),
    ('''frames=a.frames, calib=a.calib,''', '''frames=a.frames, db_root=a.db_root, calib=a.calib,'''),
    ('''FRAMES.  `--frames <root>`: <root>/<log>/<CAM>/<token>.jpg for the four cameras of the model's config (the layout sh_fetch.py extracts the OpenScene archives into).  Image''',
     '''FRAMES.  `--frames <root>`: <root>/<log>/<CAM>/<hash>.jpg for the four cameras of the model's config (the layout sh_fetch.py extracts the OpenScene archives into); a key's four
hashes are the log DB's nearest image per camera within 120 ms of the lidar_pc timestamp of its token (`--db-root`; planner.FrameResolver.resolve's rule).  Image'''),
    ('''class FrameReader:
    def __init__(self, root, cams, img_h, img_w):
        self.root, self.cams, self.h, self.w = root, tuple(cams), int(img_h), int(img_w)

    def load(self, log, token):
        import cv2
        fr = []
        for c in self.cams:
            p = os.path.join(self.root, log, c, token + ".jpg")
            im = cv2.imread(p)''', '''class DbFrameIndex:
    """(log, token) -> the relative jpg of each camera, from the log's nuPlan DB: the camera `image` row nearest in time to the token's lidar_pc timestamp, refused beyond 120 ms
    (sh_lib.frame_names == planner.FrameResolver.resolve).  Per-log tables are read once."""

    def __init__(self, db_root, cams, max_dt_ms=120.0):
        self.root, self.cams, self.max_dt, self._c = db_root, tuple(cams), float(max_dt_ms), {}

    def db_path(self, log):
        for sub in ("", "trainval", "test", "mini"):
            p = os.path.join(self.root, sub, f"{log}.db")
            if os.path.exists(p):
                return p
        return None

    def _load(self, log):
        import sqlite3
        p = self.db_path(log)
        if p is None:
            raise FileNotFoundError(f"no nuPlan DB for log {log} under {self.root}: its keys have no token -> frame map")
        c = sqlite3.connect(f"file:{p}?mode=ro", uri=True)
        try:
            ts = dict(c.execute("SELECT lower(hex(token)), timestamp FROM lidar_pc").fetchall())
            cam = {}
            for ch in self.cams:
                row = c.execute("SELECT token FROM camera WHERE channel=?", (ch,)).fetchone()
                rs = c.execute("SELECT timestamp, filename_jpg FROM image WHERE camera_token=? ORDER BY timestamp", (row[0],)).fetchall() if row else []
                cam[ch] = (np.array([r[0] for r in rs], np.int64), [r[1] for r in rs])
        finally:
            c.close()
        self._c[log] = (ts, cam)

    def names(self, log, token):
        if log not in self._c:
            self._load(log)
        ts, cam = self._c[log]
        t0, out = ts[token], []
        for ch in self.cams:
            a, nm = cam[ch]
            if a.size == 0:
                return None
            j = int(np.argmin(np.abs(a - t0)))
            if abs(int(a[j]) - t0) / 1000.0 > self.max_dt:
                return None
            out.append(nm[j])
        return out


class FrameReader:
    def __init__(self, root, cams, img_h, img_w, index: DbFrameIndex):
        self.root, self.cams, self.h, self.w, self.index = root, tuple(cams), int(img_h), int(img_w), index

    def paths(self, log, token):
        rel = self.index.names(log, token)
        if rel is None:
            raise FileNotFoundError(f"{log}/{token}: no camera frame within 120 ms in the log DB (a key without its frame is refused, never skipped)")
        return [os.path.join(self.root, r) for r in rel]

    def load(self, log, token):
        import cv2
        fr = []
        for p in self.paths(log, token):
            im = cv2.imread(p)'''),
    ('''def present_keys(index: KeyIndex, frames: str, cams, limit_logs: int = 3) -> list:
    """keys of the first `limit_logs` logs (sorted) whose four camera frames all exist under `frames`"""
    out, logs = [], 0
    for lg in index.logs:
        if not all(os.path.isdir(os.path.join(frames, lg, c)) for c in cams):
            continue
        ks = [(lg, t) for t in index.tokens(lg) if all(os.path.isfile(os.path.join(frames, lg, c, t + ".jpg")) for c in cams)]''',
     '''def present_keys(index: KeyIndex, fr, cams, limit_logs: int = 3) -> list:
    """keys of the first `limit_logs` logs (sorted) whose four camera frames all exist (the gate's smoke only)"""
    out, logs = [], 0
    for lg in index.logs:
        if not all(os.path.isdir(os.path.join(fr.root, lg, c)) for c in cams) or fr.index.db_path(lg) is None:
            continue

        def ok(t):
            try:
                return all(os.path.isfile(p) for p in fr.paths(lg, t))
            except (FileNotFoundError, KeyError):
                return False
        ks = [(lg, t) for t in index.tokens(lg) if ok(t)]'''),
    ('''    fr = FrameReader(cfg.frames, cams, model.cfg.img_h, model.cfg.img_w)
    train_index = KeyList(present_keys(index, cfg.frames, cams)) if cfg.smoke_steps else index''',
     '''    fr = FrameReader(cfg.frames, cams, model.cfg.img_h, model.cfg.img_w, DbFrameIndex(cfg.db_root, cams))
    train_index = KeyList(present_keys(index, fr, cams)) if cfg.smoke_steps else index'''),
])
sub("vdt_gate.py", [
    ('''"frames": "free", "calib": "data",''', '''"frames": "free", "db_root": "free", "calib": "data",'''),
    ('''**{f: None for f in DATA_FLAGS + OUTPUT_FLAGS + ("--frames",)}''', '''**{f: None for f in DATA_FLAGS + OUTPUT_FLAGS + ("--frames", "--db-root")}'''),
    ('''The frames (`--frames`) are READ by the smoke but are not a token-bound data flag (a 100,000-frame listing);''',
     '''The frames (`--frames`) and the nuPlan DBs (`--db-root`) are READ by the smoke but are not token-bound data flags (a 100,000-frame listing; a 1,381-DB tree);'''),
])
sub("test_vdt.py", [
    ('''        nbytes, sha = ALS.write_shard(''', '''        import sqlite3
        dbp = root / "db" / f"{lg}.db"
        dbp.parent.mkdir(exist_ok=True)
        con = sqlite3.connect(dbp)
        con.execute("CREATE TABLE lidar_pc (token BLOB, timestamp INTEGER)")
        con.execute("CREATE TABLE camera (token BLOB, channel TEXT)")
        con.execute("CREATE TABLE image (timestamp INTEGER, filename_jpg TEXT, camera_token BLOB)")
        for ci, c in enumerate(CAMS):
            con.execute("INSERT INTO camera VALUES (?,?)", (bytes([ci + 1]), c))
        for k, it in enumerate(items):
            t = 1000000 + k * 100000
            con.execute("INSERT INTO lidar_pc VALUES (?,?)", (bytes.fromhex(it["t"]), t))
            for ci, c in enumerate(CAMS):
                con.execute("INSERT INTO image VALUES (?,?,?)", (t + 7000, f"{lg}/{c}/{it['t']}.jpg", bytes([ci + 1])))
        con.commit()
        con.close()
        nbytes, sha = ALS.write_shard('''),
    ('''"--frames", str(fx["frames"]), "--calib"''', '''"--frames", str(fx["frames"]), "--db-root", str(fx["root"] / "db"), "--calib"'''),
])
print("patched")
