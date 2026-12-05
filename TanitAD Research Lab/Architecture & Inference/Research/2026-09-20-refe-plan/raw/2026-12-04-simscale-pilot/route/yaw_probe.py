"""MM 2026-12-05: are the SimScale history poses a smooth, self-consistent ego motion (so the pose-derived yaw rate is the
right input), or does the history jump at the current frame?  Reads pkls with the pull's restricted unpickler."""
import glob, io, math, sys
import numpy as np
sys.path.insert(0, '/workspace/refe/simscale')
from ss_pull import SafeUnpickler  # noqa: E402

def yaw_of(q):
    w, x, y, z = [float(v) for v in q]
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))

def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi

files = sorted(glob.glob('/workspace/refe/simscale/meta_x/*.pkl'))[:300]
rows = []
for f in files:
    fr = SafeUnpickler(io.BytesIO(open(f, 'rb').read())).load()
    P = np.array([np.asarray(fr[i]['ego2global_translation'], float)[:2] for i in range(4)])
    Y = [yaw_of(fr[i]['ego2global_rotation']) for i in range(4)]
    step = np.linalg.norm(np.diff(P, axis=0), axis=1)                      # m per 0.5 s, 3 intervals
    yr = [wrap(Y[i + 1] - Y[i]) / 0.5 for i in range(3)]                   # rad/s, 3 intervals
    cb = np.asarray(fr[3]['can_bus'], float)
    spd = float(np.linalg.norm(cb[13:16])) if len(cb) > 15 else float('nan')
    rows.append((step, yr, float(cb[15]) if len(cb) > 15 else float('nan'), float(np.linalg.norm(fr[3]['ego_dynamic_state'][:2]))))
st = np.array([r[0] for r in rows]); yr = np.array([r[1] for r in rows]); cbz = np.array([r[2] for r in rows]); v = np.array([r[3] for r in rows])
print('n', len(rows))
print('step m/0.5s mean per interval (0-1,1-2,2-3):', st.mean(0).round(3), ' speed*0.5 mean:', round(float((v * 0.5).mean()), 3))
print('jump check |step23 - step12| median %.3f m, p95 %.3f m' % (np.median(abs(st[:, 2] - st[:, 1])), np.percentile(abs(st[:, 2] - st[:, 1]), 95)))
print('yaw-rate per interval mean|.| :', np.abs(yr).mean(0).round(4), ' |yr23 - yr12| median %.4f p95 %.4f' % (np.median(abs(yr[:, 2] - yr[:, 1])), np.percentile(abs(yr[:, 2] - yr[:, 1]), 95)))
print('corr(fd yr23, yr12) %.3f   corr(fd yr23, can_bus[15]) %.3f   corr(yr12, can_bus[15]) %.3f' % (
    np.corrcoef(yr[:, 2], yr[:, 1])[0, 1], np.corrcoef(yr[:, 2], cbz)[0, 1], np.corrcoef(yr[:, 1], cbz)[0, 1]))
print('corr(step23/0.5, speed) %.4f' % np.corrcoef(st[:, 2] / 0.5, v)[0, 1])
