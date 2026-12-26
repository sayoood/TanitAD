"""SimScale pilot pull (PI go 2026-12-04 "yes, pull the 191 GB pilot onto the pod").

Pod-side, CPU/network only, no GPU.  Pulls from the PUBLIC repo OpenDriveLab/SimScale (no token):
  phase 1  simscale_pdm_v1.0-0_meta_datas.tar.gz (3.32 GB) to disk, and the shard index json;
  phase 2  stream the meta tar, keep the .pkl of the 20,000 pilot scenes (hist shards 0-19 of pdm_v1.0-0),
           read each with a RESTRICTED unpickler (numpy arrays and builtins only; any other class is refused), and
           record the current frame's (frame index NUM_HIST-1) data_path for CAM_F0/L0/R0/B0;
  phase 3  stream each hist shard (tar.gz, ~9.4 GB, never stored) and keep only those 4 jpgs per scene, ORIGINAL
           bytes (no re-encode: the trunk's own decode+resize stays the only processing), under img/<scene>/<CAM>.jpg.
Guards: a shard whose match rate is < 0.5 after phase 2 stops the job (no 180 GB pulled on a wrong mapping);
free disk >= 30 GB before every shard; member paths are never used as output paths (regex-checked names only).
Resumable: per-shard DONE markers; a rerun skips finished work.  Status: <root>/status.txt (SSPULL_RUNNING / _DONE / _STOPPED).
"""
import io, json, os, pickle, re, shutil, sys, tarfile, threading, time, traceback
import requests

REPO = 'https://huggingface.co/datasets/OpenDriveLab/SimScale/resolve/main/SimScale_data/synthetic_reaction_pdm_v1.0-0/'
META = 'simscale_pdm_v1.0-0_meta_datas.tar.gz'
HIDX = 'simscale_pdm_v1.0-0_sensor_blobs_hist.json'
SHARD = 'simscale_pdm_v1.0-0_sensor_blobs_hist/simscale_pdm_v1.0-0_sensor_blobs_hist_%d.tar.gz'
SHARDS = list(range(20))            # fixed before any data: shards 0-19 (token-hex order = quasi-random base tokens)
CAMS = ('CAM_F0', 'CAM_L0', 'CAM_R0', 'CAM_B0')
NUM_HIST = 4                         # NAVSIM: 4 history frames incl. the current one -> current = index 3
ROOT = sys.argv[1] if len(sys.argv) > 1 else '/workspace/refe/simscale'
WORKERS = int(sys.argv[2]) if len(sys.argv) > 2 else 2
OKNAME = re.compile(r'^[A-Za-z0-9._-]+$')
LOCK = threading.Lock()


def log(*a):
    with LOCK:
        with open(os.path.join(ROOT, 'logs', 'pull.log'), 'a') as f:
            f.write(time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()) + ' ' + ' '.join(str(x) for x in a) + '\n')


def status(s):
    with open(os.path.join(ROOT, 'status.txt'), 'w') as f:
        f.write(s + ' ' + time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()) + '\n')


def get(url, stream=True):
    for k in range(5):
        try:
            r = requests.get(url, stream=stream, timeout=(30, 300), allow_redirects=True)
            r.raise_for_status()
            r.raw.decode_content = False
            return r
        except Exception as e:  # noqa: BLE001
            log('GET retry', k, url[-70:], repr(e)[:200])
            time.sleep(20 * (k + 1))
    raise RuntimeError('GET failed 5x: ' + url[-80:])


class SafeUnpickler(pickle.Unpickler):
    OK = {('numpy._core.multiarray', '_reconstruct'), ('numpy._core.multiarray', 'scalar'), ('numpy', 'ndarray'),
          ('numpy._core.numeric', '_frombuffer'), ('_codecs', 'encode'),
          ('numpy', 'dtype'), ('collections', 'OrderedDict'), ('builtins', 'set'), ('builtins', 'frozenset'),
          ('builtins', 'complex'), ('builtins', 'slice'), ('builtins', 'bytearray')}

    def find_class(self, module, name):
        m = module.replace('numpy.core.', 'numpy._core.')
        if (m, name) in self.OK:
            return super().find_class(m, name)
        raise pickle.UnpicklingError('refused class %s.%s' % (module, name))


def free_gb():
    s = os.statvfs(ROOT)
    return s.f_bavail * s.f_frsize / 1e9


def phase1():
    os.makedirs(os.path.join(ROOT, 'meta'), exist_ok=True)
    hp = os.path.join(ROOT, 'meta', HIDX)
    if not os.path.exists(hp):
        r = get(REPO + HIDX, stream=False)
        open(hp + '.part', 'wb').write(r.content)
        os.replace(hp + '.part', hp)
    idx = json.load(open(hp))
    scenes = []
    for i in SHARDS:
        scenes += idx['simscale_pdm_v1.0-0_sensor_blobs_hist_%d' % i]
    assert len(scenes) == len(set(scenes)) == 20000, len(scenes)
    open(os.path.join(ROOT, 'meta', 'pilot_scenes.txt'), 'w').write('\n'.join(scenes) + '\n')
    mp = os.path.join(ROOT, 'meta', META)
    if not os.path.exists(mp):
        t0 = time.time()
        r = get(REPO + META)
        n = 0
        with open(mp + '.part', 'wb') as f:
            for b in r.raw.stream(1 << 22, decode_content=False):
                f.write(b); n += len(b)
        os.replace(mp + '.part', mp)
        log('PHASE1 meta bytes', n, 'MB/s %.1f' % (n / 1e6 / max(time.time() - t0, 1e-9)))
    return idx, scenes


def phase2(scenes):
    out = os.path.join(ROOT, 'meta', 'need.json')
    if os.path.exists(out):
        return json.load(open(out))
    want = set(scenes)
    px = os.path.join(ROOT, 'meta_x')
    os.makedirs(px, exist_ok=True)
    need, nfr, refused, first, kept = {}, {}, {}, [], 0
    with tarfile.open(os.path.join(ROOT, 'meta', META), 'r|gz') as tf:
        for m in tf:
            if len(first) < 30:
                first.append(m.name)
            if not m.isfile():
                continue
            base = os.path.basename(m.name)
            hit = [s for s in re.findall(r'[0-9a-f]{16}-00\d', base) if s in want]
            if not hit or not OKNAME.match(base):
                continue
            data = tf.extractfile(m).read()
            sc = hit[0]
            try:
                obj = SafeUnpickler(io.BytesIO(data)).load()
            except Exception as e:  # noqa: BLE001
                refused[str(e)[:120]] = refused.get(str(e)[:120], 0) + 1
                continue
            frames = obj if isinstance(obj, list) else obj.get('frames', obj) if isinstance(obj, dict) else None
            if not isinstance(frames, list) or len(frames) < NUM_HIST:
                refused['bad frame list'] = refused.get('bad frame list', 0) + 1
                continue
            nfr[len(frames)] = nfr.get(len(frames), 0) + 1
            cams = frames[NUM_HIST - 1].get('cams', {})
            paths = {c: str(cams[c]['data_path']) for c in CAMS if c in cams and cams[c].get('data_path')}
            if len(paths) != 4:
                refused['missing cams'] = refused.get('missing cams', 0) + 1
                continue
            with open(os.path.join(px, base), 'wb') as f:
                f.write(data)
            need[sc] = paths
            kept += 1
    rep = {'kept': kept, 'want': len(want), 'frame_counts': nfr, 'refused': refused, 'first_members': first,
           'example': next(iter(need.items())) if need else None}
    json.dump(rep, open(os.path.join(ROOT, 'meta', 'phase2_report.json'), 'w'), indent=1)
    log('PHASE2 kept', kept, 'of', len(want), 'frames', nfr, 'refused', refused)
    if kept < 0.99 * len(want):
        raise RuntimeError('phase 2 kept %d of %d (see meta/phase2_report.json)' % (kept, len(want)))
    json.dump(need, open(out + '.part', 'w'))
    os.replace(out + '.part', out)
    return need


def key3(p):
    return '/'.join(p.replace('\\', '/').split('/')[-3:])


def phase3_shard(i, idx, need):
    done = os.path.join(ROOT, 'done', 'shard_%02d.DONE' % i)
    if os.path.exists(done):
        return
    if free_gb() < 30:
        raise RuntimeError('free disk %.1f GB < 30' % free_gb())
    sc = idx['simscale_pdm_v1.0-0_sensor_blobs_hist_%d' % i]
    want = {key3(p): (s, c) for s in sc for c, p in need[s].items()}
    t0, nbytes, got = time.time(), [0], 0

    class Count(io.RawIOBase):
        def __init__(self, raw):
            self.raw = raw
        def readable(self):
            return True
        def readinto(self, b):
            d = self.raw.read(len(b), decode_content=False)
            n = len(d); b[:n] = d; nbytes[0] += n
            return n

    r = get(REPO + SHARD % i)
    with tarfile.open(fileobj=io.BufferedReader(Count(r.raw), 1 << 22), mode='r|gz') as tf:
        for m in tf:
            if not m.isfile():
                continue
            hit = want.get(key3(m.name))
            if hit is None:
                continue
            s, c = hit
            if not (OKNAME.match(s) and c in CAMS):
                continue
            d = os.path.join(ROOT, 'img', s)
            os.makedirs(d, exist_ok=True)
            with open(os.path.join(d, c + '.jpg.part'), 'wb') as f:
                shutil.copyfileobj(tf.extractfile(m), f)
            os.replace(os.path.join(d, c + '.jpg.part'), os.path.join(d, c + '.jpg'))
            got += 1
    rate = got / max(len(want), 1)
    log('PHASE3 shard', i, 'jpgs', got, 'of', len(want), 'rate %.4f' % rate, 'GB %.2f' % (nbytes[0] / 1e9),
        'MB/s %.1f' % (nbytes[0] / 1e6 / max(time.time() - t0, 1e-9)))
    if rate < 0.5:
        raise RuntimeError('shard %d match rate %.3f < 0.5: mapping wrong, stopping' % (i, rate))
    open(done, 'w').write(json.dumps({'jpgs': got, 'want': len(want), 'bytes': nbytes[0]}) + '\n')


def main():
    for d in ('logs', 'done', 'img'):
        os.makedirs(os.path.join(ROOT, d), exist_ok=True)
    status('SSPULL_RUNNING phase1')
    try:
        idx, scenes = phase1()
        status('SSPULL_RUNNING phase2')
        need = phase2(scenes)
        status('SSPULL_RUNNING phase3')
        phase3_shard(SHARDS[0], idx, need)          # first shard alone: the mapping guard runs before the rest
        errs = []

        def work(q):
            while True:
                with LOCK:
                    if not q or errs:
                        return
                    i = q.pop(0)
                try:
                    phase3_shard(i, idx, need)
                except Exception as e:  # noqa: BLE001
                    errs.append('shard %d: %r' % (i, e))
                    log('PHASE3 error', i, traceback.format_exc()[-600:])

        q = list(SHARDS[1:])
        th = [threading.Thread(target=work, args=(q,)) for _ in range(WORKERS)]
        [t.start() for t in th]
        [t.join() for t in th]
        if errs:
            raise RuntimeError('; '.join(errs))
        n = sum(1 for _ in os.scandir(os.path.join(ROOT, 'img')))
        log('ALL shards done; scene dirs', n)
        status('SSPULL_DONE scenes=%d' % n)
    except Exception as e:  # noqa: BLE001
        log('STOPPED', traceback.format_exc()[-1500:])
        status('SSPULL_STOPPED %r' % (str(e)[:200],))


if __name__ == '__main__':
    main()
