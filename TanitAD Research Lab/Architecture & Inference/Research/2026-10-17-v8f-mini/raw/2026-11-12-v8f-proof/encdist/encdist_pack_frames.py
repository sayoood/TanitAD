"""encdist_pack_frames.py -- card ADD175: pack only the frames the card reads, so the production builder's 37 MB-per-clip v2ep files ship as ~5 MB slim files.

  python -I encdist_pack_frames.py --rows out/TRAIN_ROWS.npz  --v2ep-dir DEV/train_frames --out SHIP/train_frames      (training rows: clips, clip_idx, t)
  python -I encdist_pack_frames.py --sel  ref/S2_SEL.npz      --v2ep-dir DEV/read_frames  --out SHIP/read_frames       (MID + FAR read rows)
Each <clip>.v2ep.pt -> <clip>.slim.pt holding the PNG bytes of the needed cache steps only (identical bytes, so identical pixels). CPU, dev box. The v2ep files themselves
come from the PRODUCTION frame builder (pod_build_b1_epcache.py, the route AR-2 reproduced bit for bit; see chain_v8f_lora_ar2.sh devbuild_cmd).
"""
import argparse, os, sys
sys.dont_write_bytecode = True
_H = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
if _H not in sys.path:
    sys.path.insert(0, _H)
import numpy as np
import torch
import encdist_core as C


def needed(a):
    need = {}
    if a.rows:
        z = np.load(a.rows, allow_pickle=True)
        for j, g in zip(z["clip_idx"], z["t"]):
            need.setdefault(str(z["clips"][j]), set()).add(int(g))
    if a.sel:
        z = np.load(a.sel, allow_pickle=True)
        for b in ("MID", "FAR"):
            for j, g in zip(z[f"{b}_clip_idx"], z[f"{b}_t"]):
                need.setdefault(str(z[f"{b}_clips"][j]), set()).add(int(g))
    return need


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows"); ap.add_argument("--sel"); ap.add_argument("--v2ep-dir", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    tot_in = tot_out = n = 0
    for clip, steps in sorted(needed(a).items()):
        src = f"{a.v2ep_dir}/{clip}.v2ep.pt"
        o = torch.load(src, map_location="cpu", weights_only=False)
        torch.save(C.pack_slim(o, steps), f"{a.out}/{clip}.slim.pt")
        tot_in += os.path.getsize(src); tot_out += os.path.getsize(f"{a.out}/{clip}.slim.pt"); n += 1
    print(f"packed {n} clips: {tot_in / 2 ** 30:.2f} GiB -> {tot_out / 2 ** 30:.2f} GiB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
