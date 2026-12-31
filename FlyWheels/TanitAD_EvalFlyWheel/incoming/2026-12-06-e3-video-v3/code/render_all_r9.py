"""render_all_r9.py -- render every picked episode: per-episode MP4 + one still (the fresh frame of the snapshot with the LARGEST selected-path ADE 0.5-2 s: the model's worst moment in the
episode, chosen by the number, never by eye) + a RENDER_LOG.jsonl line.  Resumable (skips an existing MP4).   python render_all_r9.py --picks PICKS.json --heads-root heads_r9 --videos-dir videos --stills-dir stills --log RENDER_LOG.jsonl"""
import argparse, json, os, sys, time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import render_r9_video as R9  # noqa: E402
import r9v_data as D9  # noqa: E402
import r8v_data as D  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--picks", required=True); ap.add_argument("--heads-root", required=True); ap.add_argument("--videos-dir", required=True)
    ap.add_argument("--stills-dir", required=True); ap.add_argument("--log", required=True); ap.add_argument("--only", default=None)
    ap.add_argument("--box-p-thr", type=float, default=0.266); ap.add_argument("--crf", type=int, default=18)
    a = ap.parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    B = D9.R9Bank()
    keep = None if a.only is None else {int(x) for x in a.only.split(",")}
    Path(a.videos_dir).mkdir(parents=True, exist_ok=True); Path(a.stills_dir).mkdir(parents=True, exist_ok=True)
    for p in json.load(open(a.picks))["picks"]:
        ci, role = p["ep"], p["role"]
        if keep is not None and ci not in keep:
            continue
        hd = Path(a.heads_root) / f"ep{ci}"
        out = Path(a.videos_dir) / f"E3_ep{ci:03d}_{role}.mp4"
        if not (hd / f"heads_ep{ci:03d}.npz").exists():
            print(f"ep{ci}: no heads dump yet, skipped", flush=True); continue
        if out.exists():
            print(f"ep{ci}: exists, skipped", flush=True); continue
        ep = R9.Episode9(B, ci, str(hd), a.box_p_thr)
        j = int(np.nanargmax(ep.ade2)); raw = int(ep.ws[j]) + D.K
        png = Path(a.stills_dir) / f"E3_ep{ci:03d}_{role}_still_raw{raw}.png"
        ep.render(raw, role).save(png)
        del ep
        res = R9.render_episode(B, ci, str(out), str(hd), role, a.box_p_thr, crf=a.crf)
        res.update(role=role, still=str(png), still_rule="fresh frame of the snapshot with the max selected-path ADE 0.5-2 s", still_raw_frame=raw,
                   mp4_bytes=out.stat().st_size, rendered_at=time.strftime("%Y-%m-%dT%H:%M:%S"))
        with open(a.log, "a", encoding="utf-8") as f:
            f.write(json.dumps(res, default=str) + "\n")
        print(f"ep{ci} done {res['wall_s']}s {res['mp4_bytes'] / 1e6:.1f} MB", flush=True)


if __name__ == "__main__":
    main()
