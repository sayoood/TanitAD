"""make_inputs.py -- PREREG_TRAINCLIP_DRAFT: pick 141 TRAINING clips by a fixed rule, write the grid, copy their cache files, write the four argv files.
usage: python -I make_inputs.py [--dry] [--selftest]
 --dry      writes SELECTION.json, grid_trainclip.json and argv/*.txt, copies NO clip file.
 (default)  also copies the 141 clip files (about 0.6 GB) into C:/Users/Admin/deepbank/trainclip_tmp/cache/eval/clips and checks every md5 against the train manifest.
Nothing outside trainclip/ and C:/Users/Admin/deepbank/trainclip_tmp/ is written. The rule (all fixed before any number):
  pool        = the manifest of the arms' training cache E:/TanitAD-scratch/lever3/cache_union/train (14,512 clips; BS_s0/s1, BS4_s0/s1 all train on it: their argv.json)
  part        = repack.part == "corpus" (4,512 clips: the SAME encoder module sha 361bc287 as the eval-141 cache; the 10k part used another encoder)
  windows     = t = 35, 39, 43, ... (t = 3 mod 4, first 35) while t + 30 <= n_frames - 2   (reproduces grid_p30.json on all 141 eval clips: checked here)
  pick        = candidates ordered by sha256(clip_id) hex ascending; the first 139 with n_frames 101 and the first 2 with n_frames 104
                (eval-141 has 139 clips of 9 windows and 2 of 10 windows: 1,271 windows; the same count here)"""
import hashlib
import json
import os
import shutil
import sys

H = "F:/TanitAD-scratch/rollhist/deepbank/next_recov"
D = H + "/trainclip"
POOL = "E:/TanitAD-scratch/lever3/cache_union"
EVAL = "E:/Projects/TanitAD-artifacts/sfresh_inputs/cache"
GRID_EVAL = "F:/TanitAD-scratch/rollhist/lever3/read_inputs/grid_p30.json"
T = "C:/Users/Admin/deepbank/trainclip_tmp"
CACHE = T + "/cache"                                  # --eval-cache of the new rollouts: CACHE/eval/clips/<clip>.pt
JOIN = "C:/Users/Admin/lever3/merged/join_union.npz"  # the training join (clip index = row of J["clip"]): the arms' own --join-train
TRACKS = "C:/Users/Admin/lever3/merged/native_tracks_union.pt"
ARGV_SRC = {"BS": H + "/bsr/out/t1/I10BS_RR50E1P30_s{k}/argv.txt", "BS4": H + "/bs4r/out/t1/I10BS4_RR50E1P30_s{k}/argv.txt"}
N_PER_FRAMES = {101: 139, 104: 2}
SWAP = ("--tracks", "--eval-cache", "--eval-grid", "--eval-join")        # the only values that change besides the path flags
PATHS = ("--out-dir", "--dump-ticks", "--readout-log", "--rule-log")      # offset_replay.py rewrites these itself


def windows_of(n_frames):
    out, t = [], 35
    while t + 30 <= n_frames - 2:
        out.append(t)
        t += 4
    return out


def manifest(path):
    ents = {}
    for ln in open(path, encoding="utf-8"):
        if ln.strip():
            d = json.loads(ln)
            ents[d["clip"]] = d
    return ents


def pick(man, part="corpus"):
    cand = sorted((c for c, d in man.items() if d.get("repack", {}).get("part") == part), key=lambda c: hashlib.sha256(c.encode("utf-8")).hexdigest())
    chosen = []
    for nf, k in N_PER_FRAMES.items():
        got = [c for c in cand if man[c]["n_frames"] == nf][:k]
        if len(got) != k:
            raise SystemExit(f"REFUSED: only {len(got)} {part} clips with {nf} frames, {k} needed")
        chosen += got
    return sorted(chosen, key=lambda c: hashlib.sha256(c.encode("utf-8")).hexdigest())


def grid_of(chosen, man):
    w = {c: windows_of(man[c]["n_frames"]) for c in chosen}
    return {"order": list(chosen), "windows": w, "n_windows": sum(len(v) for v in w.values()),
            "source": "make_inputs.py: t = 35 + 4 i while t + 30 <= n_frames - 2; clips = first 139 (101 frames) + first 2 (104 frames) of the corpus part by sha256(clip_id)"}


def argv_of(kind, k, grid_path):
    src = ARGV_SRC[kind].format(k=k)
    lines = [ln.rstrip("\n") for ln in open(src, encoding="utf-8") if ln.strip()]
    new = {"--tracks": TRACKS, "--eval-cache": CACHE, "--eval-grid": grid_path, "--eval-join": JOIN}
    out = list(lines)
    for f, v in new.items():
        assert out.count(f) == 1, (src, f)
        out[out.index(f) + 1] = v
    # the argv rule: only SWAP values differ (the path flags are rewritten by offset_replay.py and are left as banked)
    diffs = [(i, lines[i], out[i]) for i in range(len(lines)) if lines[i] != out[i]]
    assert all(out[i - 1] in SWAP for i, _, _ in diffs) and len(diffs) == 4, diffs
    return out, diffs


def check_window_rule():
    g = json.load(open(GRID_EVAL, encoding="utf-8")); em = manifest(EVAL + "/eval/manifest.jsonl")
    bad = [c for c in g["order"] if windows_of(em[c]["n_frames"]) != g["windows"][c]]
    assert not bad and len(g["order"]) == 141 and g["n_windows"] == 1271, bad[:3]
    return {"eval_clips_checked": 141, "reproduced": 141, "n_windows": g["n_windows"]}


def main():
    dry = "--dry" in sys.argv
    os.makedirs(D + "/argv", exist_ok=True)
    wr = check_window_rule()
    man = manifest(POOL + "/train/manifest.jsonl")
    chosen = pick(man)
    grid = grid_of(chosen, man)
    assert len(chosen) == 141 and grid["n_windows"] == 1271, (len(chosen), grid["n_windows"])
    gp = D + "/grid_trainclip.json"
    json.dump(grid, open(gp, "w", encoding="utf-8", newline="\n"), indent=0)
    with open(gp, "rb") as fh:
        gsha = hashlib.sha256(fh.read()).hexdigest()
    import numpy as np
    jclip = set(np.load(JOIN, allow_pickle=False)["clip"].tolist())
    assert all(c in jclip for c in chosen), "a chosen clip is not in the training join"
    argvs = {}
    for kind in ("BS", "BS4"):
        for k in (0, 1):
            a, diffs = argv_of(kind, k, gp)
            fn = f"{D}/argv/{kind}_s{k}.txt"
            open(fn, "w", encoding="utf-8", newline="\n").write("\n".join(a) + "\n")
            argvs[f"{kind}_s{k}"] = {"file": fn, "n_tokens": len(a), "n_diffs_vs_banked": len(diffs), "banked": ARGV_SRC[kind].format(k=k)}
    rec = {"rule": __doc__, "pool_manifest": POOL + "/train/manifest.jsonl", "n_pool": len(man), "part": "corpus", "n_clips": len(chosen), "clips": chosen,
           "n_windows": grid["n_windows"], "grid": gp, "grid_sha256": gsha, "window_rule_check_on_eval141": wr, "join": JOIN, "tracks": TRACKS, "cache_for_reader": CACHE,
           "n_frames": {c: man[c]["n_frames"] for c in chosen}, "argv": argvs, "copied": not dry}
    if not dry:
        dst = CACHE + "/eval/clips"
        os.makedirs(dst, exist_ok=True)
        free = shutil.disk_usage("C:/").free / 2**30
        need = sum(man[c]["bytes"] for c in chosen) / 2**30
        if free < need + 5:
            raise SystemExit(f"REFUSED: C: free {free:.1f} GiB < need {need:.2f} + 5")
        for c in chosen:
            f = dst + f"/{c}.pt"
            if not (os.path.isfile(f) and os.path.getsize(f) == man[c]["bytes"]):
                shutil.copyfile(POOL + "/train/" + man[c]["file"], f)
            h = hashlib.md5(open(f, "rb").read()).hexdigest()
            assert h == man[c]["md5"], (c, h, man[c]["md5"])
        with open(CACHE + "/eval/manifest.jsonl", "w", encoding="utf-8", newline="\n") as fh:
            for c in chosen:
                fh.write(json.dumps(man[c]) + "\n")
        rec["copied_gib"] = need
    json.dump(rec, open(D + "/SELECTION.json", "w", encoding="utf-8", newline="\n"), indent=1)
    print("SELECTION", len(chosen), "clips", grid["n_windows"], "windows; copied", not dry, "grid sha256", gsha[:12])


def selftest():
    assert windows_of(101) == [35, 39, 43, 47, 51, 55, 59, 63, 67] and windows_of(104)[-1] == 71 and len(windows_of(104)) == 10
    man = {f"c{i}": {"n_frames": 101 if i % 3 else 104, "repack": {"part": "corpus"}} for i in range(900)}
    man["x"] = {"n_frames": 101, "repack": {"part": "10k"}}
    p = pick(man)
    assert len(p) == 141 and "x" not in p and sum(man[c]["n_frames"] == 104 for c in p) == 2 and p == pick(man)
    assert grid_of(p, man)["n_windows"] == 139 * 9 + 2 * 10
    print("make_inputs selftest PASS")


if __name__ == "__main__":
    selftest() if "--selftest" in sys.argv else main()
