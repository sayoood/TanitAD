"""ev_driver.py -- render both evidence reels: 6 clips each (3 at a time), concat with chapters, a 1280x720 phone copy, manifest (MM 4a3d05 2026-12-12)."""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import nv_render as N  # noqa: E402

ROOT = HERE.parent / "out"
FF = N.ffmpeg_exe()
FP = str(Path(FF).with_name("ffprobe.exe"))
NAMES = {"PROGRESS": "TanitAD_navtest_planner_progress", "BEVPATH": "TanitAD_navtest_bev_path_test", "HIER": "TanitAD_navtest_R10H_hierarchy", "HIER2": "TanitAD_navtest_R10H_all_outputs_v2"}   # v2 2026-12-21 pm: navtrain-fitted detections + labels, crf 16 slow
SETS_RUN = sys.argv[1:] or ["PROGRESS", "BEVPATH"]


def RENDER(st):
    """HIER2 (every R10-H output, 2026-12-21) has its own renderer; the other sets go through ev_render.py."""
    return [str(HERE / "hier2_render.py")] if st == "HIER2" else [str(HERE / "ev_render.py"), st]


def probe(p):
    r = subprocess.run([FP, "-v", "error", "-select_streams", "v:0", "-count_packets", "-show_entries", "stream=codec_name,width,height,nb_read_packets:format=duration", "-of", "json", str(p)],
                       capture_output=True, text=True, encoding="utf-8", check=True)
    j = json.loads(r.stdout)
    s = j["streams"][0]
    return {"w": s["width"], "h": s["height"], "packets": int(s["nb_read_packets"]), "s": round(float(j["format"]["duration"]), 2)}


man = json.loads((ROOT / "MANIFEST.json").read_text(encoding="utf-8")) if (ROOT / "MANIFEST.json").exists() else {}
for st in SETS_RUN:
    nm = NAMES[st]
    d = ROOT / st
    clips = [d / f"clip{i}.mp4" for i in range(6)]
    todo = [i for i in range(6) if not (clips[i].exists() and "CLIP-OK" in (d / f"clip{i}.log").read_text())] if d.exists() else list(range(6))
    d.mkdir(parents=True, exist_ok=True)
    for g in (todo[:2], todo[2:4], todo[4:]):
        ps = [subprocess.Popen([sys.executable] + RENDER(st) + ["clip", "--clip", str(i), "--out", str(clips[i])], stdout=open(d / f"clip{i}.log", "w"), stderr=subprocess.STDOUT) for i in g]
        rcs = [p.wait() for p in ps]
        assert all(r == 0 for r in rcs), (st, list(g), rcs)
    subprocess.run([sys.executable] + RENDER(st) + ["cards", "--out", str(d / "cards")], check=True, stdout=subprocess.DEVNULL)
    parts = [d / "cards/title.mp4"] + clips + [d / "cards/closing.mp4"]
    (d / "concat.txt").write_text("".join(f"file '{str(p).replace(chr(92), '/')}'\n" for p in parts), encoding="utf-8")
    t, meta = 0.0, [";FFMETADATA1"]
    for p, lab in zip(parts, ["Title"] + [f"Clip {i + 1}" for i in range(6)] + ["Result"]):
        s = probe(p)["s"]
        meta += ["[CHAPTER]", "TIMEBASE=1/1000", f"START={int(t * 1000)}", f"END={int((t + s) * 1000)}", f"title={lab}"]
        t += s
    (d / "chapters.txt").write_text("\n".join(meta) + "\n", encoding="utf-8")
    full, phone = ROOT / f"{nm}_1080p.mp4", ROOT / f"{nm}_720p.mp4"
    subprocess.run([FF, "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(d / "concat.txt"), "-i", str(d / "chapters.txt"), "-map_metadata", "1", "-map_chapters", "1", "-c", "copy", "-movflags", "+faststart", str(full)], check=True)
    subprocess.run([FF, "-y", "-loglevel", "error", "-i", str(full), "-vf", "scale=1280:720:flags=lanczos", "-c:v", "libx264", "-preset", "slow", "-crf", "22", "-threads", "4", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(phone)], check=True)
    want = sum(probe(p)["packets"] for p in parts)
    for f in (full, phone):
        pr = probe(f)
        assert pr["packets"] == want, (f.name, pr, want)
        man[f.name] = {**pr, "MB": round(f.stat().st_size / 1e6, 1), "sha256": hashlib.sha256(f.read_bytes()).hexdigest()}
        print(f.name, man[f.name], flush=True)
(ROOT / "MANIFEST.json").write_text(json.dumps(man, indent=1), encoding="utf-8")
print("ZZEVID-DONE")
