"""test: BandedMap.sample == planes_from_banded(...).code at the SAME 10 cm cells (exact), and within 1 cell at 3x3 jitter, on random logits (synthetic) or a real heads npz (--heads <npz> --j N)."""
import sys, numpy as np, torch
sys.path.insert(0, "C:/Users/Admin/e3video_work/v3/code")
from banded_draw import BandedMap
from tanitad.eval import map_planes as MP
from tanitad.models import map_banded as MB

def run(logits, unobs):
    mb = {"logits": [torch.from_numpy(np.asarray(z, np.float32))[None] for z in logits], "unobs": [torch.from_numpy(np.asarray(u))[None] for u in unobs]}
    pl = MP.planes_from_banded(mb, x_max_m=100.0, y_half_m=30.0)
    ref = pl.code[0].numpy().astype(np.int16)                 # [1000, 600] 10 cm raster
    refun = pl.unobs[0].numpy().astype(bool)
    bm = BandedMap(logits, unobs)
    # sample at every 10 cm cell centre of a 1/4 subsample + random points
    rng = np.random.default_rng(0)
    xs = rng.uniform(0.0, 99.99, 200000); ys = rng.uniform(-29.99, 29.99, 200000)
    code, un, band = bm.sample(np.stack([xs, ys], 1))
    ri, ci = np.floor(xs / 0.1).astype(int), np.floor((ys + 30.0) / 0.1).astype(int)
    exact = float((code == ref[ri, ci]).mean()); exun = float((un == refun[ri, ci]).mean())
    # tolerance: a pixel centre may sit within 1 fine cell of a boundary -> accept a match anywhere in the 3x3 fine neighbourhood
    ok = np.zeros(len(xs), bool)
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            ok |= code == ref[np.clip(ri + dr, 0, 999), np.clip(ci + dc, 0, 599)]
    return {"near_m": bm.near_m, "n": len(xs), "exact_match_frac": exact, "unobs_exact_frac": exun, "match_within_1_cell_frac": float(ok.mean()), "bands_seen": sorted(set(band.tolist()))}

if __name__ == "__main__":
    if "--heads" in sys.argv:
        z = np.load(sys.argv[sys.argv.index("--heads") + 1]); j = int(sys.argv[sys.argv.index("--j") + 1])
        print("REAL", run([z[f"mapbanded_logits_{b}"][j] for b in range(3)], [z[f"mapbanded_unobs_{b}"][j] for b in range(3)]))
    else:
        rng = np.random.default_rng(1)
        for near in (20.0, 10.0):
            g = MB.band_geometry(100.0, 30.0, near)
            lg = [rng.normal(0, 3, (10, b.rows, b.cols)).astype(np.float16) for b in g]
            un = [rng.random((b.rows, b.cols)) < 0.2 for b in g]
            print("SYNTH", run(lg, un))
