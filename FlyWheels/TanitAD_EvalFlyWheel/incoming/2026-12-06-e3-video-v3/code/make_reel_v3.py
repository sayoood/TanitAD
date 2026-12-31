"""make_reel_v3.py -- 2-episode reel of the v3 per-frame videos (ep60 TURN, ep103 STOP): intro card, [card + video] each, end card; ffmpeg concat (stream copy)."""
import argparse, json, subprocess, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import render_r8_video as R

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--videos-dir", required=True); ap.add_argument("--out", required=True); a = ap.parse_args()
    vd = Path(a.videos_dir); tmp = vd / "_reel_parts"; tmp.mkdir(parents=True, exist_ok=True)
    eps = [(60, "TURN", "the PI's remark frame: ep60 raw 103 (t = 10.3 s)"), (103, "STOP", "traffic-light stop and standstill")]
    parts = []
    intro = R.title_card(["refcv9 E3 (K2DC02)  EMA step 73,280  -  evidence reel v3 (per-frame inference)"],
                         ["every one of the 10 Hz frames has its own CPU model forward: no held snapshot, no warp (age 0)",
                          "predicted map = the BANDED head at native cells: near 0.1 m (0-20 m), mid 0.25 m (20-40 m), far 0.5 m (40-100 m); seams labelled",
                          "OPEN-LOOP on LOGGED frames: the car is the logged car, the model does not drive it - not closed-loop driving"])
    p = tmp / "v3_00_intro.mp4"; R.write_card(str(p), intro, 6.0); parts.append(p)
    for k, (ep, role, why) in enumerate(eps, 1):
        pc = tmp / f"v3_{k:02d}_card.mp4"; R.write_card(str(pc), R.title_card([f"{k}/{len(eps)}   episode {ep}   [{role}]", why]), 4.0); parts.append(pc)
        parts.append(vd / f"E3v3_ep{ep:03d}_{role}.mp4")
    pe = tmp / "v3_99_end.mp4"; R.write_card(str(pe), R.title_card(["end of reel"], ["numbers are from this CPU re-forward of model_ema.pt (tier T0/T1 open loop); the scored E3-read numbers live in the E3 read artifacts"]), 4.0); parts.append(pe)
    lst = tmp / "concat_v3.txt"; lst.write_text("".join(f"file '{Path(x).as_posix()}'\n" for x in parts), encoding="utf-8")
    rc = subprocess.call([R.ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy", "-movflags", "+faststart", a.out])
    if rc: raise SystemExit(f"ffmpeg concat exited {rc}")
    print(json.dumps({"reel": a.out}))
main()
