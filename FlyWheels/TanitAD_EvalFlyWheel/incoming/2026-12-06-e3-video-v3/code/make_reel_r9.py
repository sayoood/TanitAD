"""make_reel_r9.py -- ONE reel from the per-episode refcv9 videos: intro card, then [card + episode video] per pick, end card.  ffmpeg concat (stream copy; cards use the episodes' encoder settings).
python make_reel_r9.py --picks raw/PICKS_E3.json --videos-dir C:/Users/Admin/e3video_work/videos --out .../E3_REEL.mp4"""
from __future__ import annotations
import argparse, json, subprocess, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import render_r8_video as R  # noqa: E402

ROLE_TXT = {"LOW": "one of the 2 LOWEST per-episode ADE 0.5-2 s (E3 read, Thor seed 0)", "MEDIAN": "one of the 2 episodes NEAREST the median per-episode ADE 0.5-2 s",
            "HIGH": "one of the 2 HIGHEST per-episode ADE 0.5-2 s", "TURN": "largest ego-frame lateral displacement at 6 s (GT) over the episode's windows",
            "STOP": "largest GT deceleration over 6 s (v0 - GT speed at +6 s): stop / slow-down scene"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--picks", required=True); ap.add_argument("--videos-dir", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--only", default=None, help="comma list of episode ids (default: all picks)")
    a = ap.parse_args()
    pk = json.load(open(a.picks, encoding="utf-8"))["picks"]
    if a.only:
        keep = {int(x) for x in a.only.split(",")}; pk = [p for p in pk if p["ep"] in keep]
    vd = Path(a.videos_dir); tmp = vd / "_reel_parts"; tmp.mkdir(parents=True, exist_ok=True)
    parts = []
    intro = R.title_card(["refcv9 E3 (K2DC02)  EMA step 73,280  -  evidence reel",
                          f"{len(pk)} full eval139 episodes picked BY A RULE written before rendering (EPISODE_RULE.md), never by how they look",
                          "OPEN-LOOP on LOGGED frames: the car is the logged car, the model does not drive it - not closed-loop driving"],
                         ["camera: 149-candidate fan (colour = selection score), SELECTED path (orange), GT future (green dashed)",
                          "BEV: predicted map (1 m channels), predicted boxes (amber) vs GT agents (blue), tactical goal point",
                          "tactical head bars, HUD (speed, target speed, selected-path error), per-snapshot ADE strip",
                          "10 Hz native; one model snapshot every 5th frame (2 Hz), held and re-framed in between; strategic OFF"])
    p = tmp / "00_intro.mp4"; R.write_card(str(p), intro, 6.0); parts.append(p)
    for k, pi in enumerate(pk, 1):
        card = R.title_card([f"{k}/{len(pk)}   episode {pi['ep']}   [{pi['role']}]", ROLE_TXT[pi["role"]]],
                            [f"episode ADE 0.5-2 s = {pi['ade_0_2s_m']:.3f} m  (median over 139 episodes {json.load(open(a.picks))['median_ade_0_2s_m']:.3f} m)",
                             f"max |lateral| at 6 s = {pi['max_abs_lat_6s_m']:.1f} m   max GT decel over 6 s = {pi['max_decel_6s_ms']:.1f} m/s"])
        pc = tmp / f"{k:02d}_card.mp4"; R.write_card(str(pc), card, 4.0); parts.append(pc)
        parts.append(vd / f"E3_ep{pi['ep']:03d}_{pi['role']}.mp4")
    end = R.title_card(["end of reel"], ["ADE = mean displacement error of the selected plan slots vs the logged future (0.5..2 s); numbers are from this CPU re-forward of model_ema.pt",
                                         "scored E3-read numbers (GPU, 4,754 windows, paired bootstrap) live in the E3 read artifacts, not in this video"])
    pe = tmp / "99_end.mp4"; R.write_card(str(pe), end, 4.0); parts.append(pe)
    lst = tmp / "concat.txt"
    lst.write_text("".join(f"file '{Path(x).as_posix()}'\n" for x in parts), encoding="utf-8")
    rc = subprocess.call([R.ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy", "-movflags", "+faststart", a.out])
    if rc:
        raise SystemExit(f"ffmpeg concat exited {rc}")
    print(json.dumps({"reel": a.out, "parts": [str(x) for x in parts]}, indent=1))

if __name__ == "__main__":
    main()
