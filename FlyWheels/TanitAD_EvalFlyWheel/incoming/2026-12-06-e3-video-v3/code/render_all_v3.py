"""render_all_v3.py -- per-frame (10 Hz) episodes: MP4 + stills + frame-count verification.  Resume rule: an existing MP4 is kept ONLY if ffprobe's decoded frame count == the episode's frame count; otherwise it is deleted (by count, never by size) and re-rendered.
python render_all_v3.py --eps 60:TURN,103:STOP --heads-root work/heads_v3 --videos-dir videos --stills-dir stills --log RENDER_LOG.jsonl"""
import argparse, json, os, subprocess, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import render_r9_video as R9  # noqa: E402
import r9v_data as D9  # noqa: E402
import render_r8_video as R8  # noqa: E402


def probe_frames(p):
    ff = R8.ffmpeg_exe()
    pr = Path(ff).with_name("ffprobe.exe") if Path(ff).suffix else Path("ffprobe")
    exe = str(pr) if pr.exists() else "ffprobe"
    r = subprocess.run([exe, "-v", "error", "-count_frames", "-select_streams", "v:0", "-show_entries", "stream=nb_read_frames", "-of", "csv=p=0", str(p)], capture_output=True, text=True, encoding="utf-8")
    try:
        return int(r.stdout.strip())
    except ValueError:
        return -1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eps", required=True, help="60:TURN,103:STOP"); ap.add_argument("--heads-root", required=True); ap.add_argument("--videos-dir", required=True)
    ap.add_argument("--stills-dir", required=True); ap.add_argument("--log", required=True); ap.add_argument("--crf", type=int, default=18)
    ap.add_argument("--stills", default="60:103,103:140", help="ep:raw,... extra stills (PI frame, standstill)")
    a = ap.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    B = D9.R9Bank()
    Path(a.videos_dir).mkdir(parents=True, exist_ok=True); Path(a.stills_dir).mkdir(parents=True, exist_ok=True)
    stills = {}
    for x in a.stills.split(","):
        e, r = x.split(":"); stills.setdefault(int(e), []).append(int(r))
    for spec in a.eps.split(","):
        ci, role = int(spec.split(":")[0]), spec.split(":")[1]
        hd = Path(a.heads_root) / f"ep{ci}"
        out = Path(a.videos_dir) / f"E3v3_ep{ci:03d}_{role}.mp4"
        ep = R9.Episode9(B, ci, str(hd), roll_dir=str(hd / "roll"))
        nfr = ep.R
        if out.exists():
            got = probe_frames(out)
            if got == nfr:
                print(f"ep{ci}: complete ({got} frames), skipped", flush=True); continue
            print(f"ep{ci}: {out.name} has {got} frames != {nfr}: deleting the partial file (by frame count)", flush=True)
            out.unlink()
        for raw in stills.get(ci, []):
            ep.render(raw, role).save(Path(a.stills_dir) / f"E3v3_ep{ci:03d}_{role}_still_raw{raw}.png")
        del ep
        res = R9.render_episode(B, ci, str(out), str(hd), role, crf=a.crf, roll_dir=str(hd / "roll"))
        got = probe_frames(out)
        res.update(role=role, mp4_bytes=out.stat().st_size, ffprobe_frames=got, frames_expected=nfr, frames_ok=(got == nfr), rendered_at=time.strftime("%Y-%m-%dT%H:%M:%S"))
        with open(a.log, "a", encoding="utf-8") as f:
            f.write(json.dumps(res, default=str) + "\n")
        print(f"ep{ci} done {res['wall_s']}s {res['mp4_bytes'] / 1e6:.1f} MB frames {got}/{nfr}", flush=True)
        if got != nfr:
            out.unlink(); raise SystemExit(f"ep{ci}: frame count {got} != {nfr}; file deleted")


if __name__ == "__main__":
    main()
