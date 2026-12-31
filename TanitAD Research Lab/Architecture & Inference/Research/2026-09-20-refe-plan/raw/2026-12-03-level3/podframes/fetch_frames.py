#!/usr/bin/env python3
"""REFe Level-2 camera frames, POD-SIDE fetch (stdlib only).  Runs on the pod: python3 fetch_frames.py [--workers 3]
Reads /workspace/refe/index_l2.csv and /workspace/refe/fetch/archive_map.json (archive -> logs, public OpenScene camera archives).
Per archive: stream it (curl | tar, nothing of the archive is stored, so nothing to delete), extract ONLY the needed members unchanged
to /workspace/refe/frames/<log>/<CAM>/<name>.jpg (atomic .part -> rename), stop reading when all are found. Resumable (present files skipped).
At the end: presence check, sha256 of every file -> fetch/frames_sha256.tsv, index_l2_pod.csv, DONE or FAILED.
"""
import argparse, csv, hashlib, json, os, subprocess, sys, tarfile, threading, time
from concurrent.futures import ThreadPoolExecutor

W = "/workspace/refe"
FR = f"{W}/frames"
PREFIX = "openscene-v1.1/sensor_blobs/trainval/"
LOCK = threading.Lock()
LOG = open(f"{W}/logs/fetch_frames.log", "a", buffering=1)


def say(m):
    with LOCK:
        LOG.write(f"[{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}] {m}\n")


def rel_of(win):
    for k in ("/safehead_cache/frames/", "/vdactrk_frames/"):
        if k in win:
            return win.split(k, 1)[1]
    raise ValueError(win)


def load_rows():
    return list(csv.DictReader(open(f"{W}/index_l2.csv", newline="")))


def do_archive(a, need_by_log):
    name = a["name"]
    need = {r for l in a["logs"] for r in need_by_log[l]}
    todo = {r for r in need if not os.path.exists(f"{FR}/{r}")}
    if not todo:
        say(f"SKIP {name}: all {len(need)} present")
        return name, 0, len(need)
    say(f"START {name} bytes={a['bytes']} need={len(need)} todo={len(todo)}")
    t0, got, nb, att = time.time(), 0, 0, 0
    while todo and att < 5:
        att += 1
        p = subprocess.Popen(["curl", "-sL", "--fail", "--retry", "3", "--retry-delay", "5", "--speed-limit", "20000", "--speed-time", "120", a["url"]],
                             stdout=subprocess.PIPE, bufsize=1 << 22)
        err = None
        try:
            tf = tarfile.open(fileobj=p.stdout, mode="r|gz")
            for m in tf:
                if not m.isfile() or not m.name.startswith(PREFIX):
                    continue
                rel = m.name[len(PREFIX):]
                if rel in todo:
                    data = tf.extractfile(m).read()
                    dst = f"{FR}/{rel}"
                    os.makedirs(os.path.dirname(dst), exist_ok=True)
                    with open(dst + ".part", "wb") as f:
                        f.write(data)
                    os.replace(dst + ".part", dst)
                    todo.discard(rel)
                    got += 1
                    nb += len(data)
                    if not todo:
                        break
        except Exception as e:
            err = f"{type(e).__name__}: {e}"
            say(f"STREAM ERROR {name} attempt {att}: {err}")
        finally:
            p.kill()
            p.wait()
        if todo and err is None:
            say(f"{name}: stream ended cleanly, {len(todo)} needed files not in archive")
            break
        if todo:
            time.sleep(10 * att)
    say(f"{'DONE' if not todo else 'INCOMPLETE'} {name}: extracted {got} ({nb/1e6:.0f} MB) missing {len(todo)} in {time.time()-t0:.0f} s attempts {att}")
    return name, len(todo), len(need)


def verify_and_index(rows):
    allrel = []
    for r in rows:
        allrel += [rel_of(x) for x in r["frames"].split("|")]
    uniq = sorted(set(allrel))
    say(f"VERIFY: {len(allrel)} frame refs, {len(uniq)} unique files")
    missing = [r for r in uniq if not os.path.exists(f"{FR}/{r}")]
    if missing:
        open(f"{W}/fetch/missing_files.txt", "w").write("\n".join(missing) + "\n")
        return False, f"{len(missing)} missing files (fetch/missing_files.txt)"
    with open(f"{W}/fetch/frames_sha256.tsv.tmp", "w") as o:
        for r in uniq:
            h = hashlib.sha256()
            with open(f"{FR}/{r}", "rb") as f:
                for blk in iter(lambda: f.read(1 << 20), b""):
                    h.update(blk)
            o.write(f"{r}\t{os.path.getsize(f'{FR}/{r}')}\t{h.hexdigest()}\n")
    os.replace(f"{W}/fetch/frames_sha256.tsv.tmp", f"{W}/fetch/frames_sha256.tsv")
    with open(f"{W}/index_l2_pod.csv", "w", newline="") as o:
        wr = csv.writer(o, lineterminator="\n")
        wr.writerow(list(rows[0].keys()))
        for r in rows:
            r = dict(r)
            r["frames"] = "|".join(f"{FR}/{rel_of(x)}" for x in r["frames"].split("|"))
            wr.writerow(list(r.values()))
    s = hashlib.sha256(open(f"{W}/index_l2_pod.csv", "rb").read()).hexdigest()
    open(f"{W}/index_l2_pod.sha256", "w").write(f"{s}  index_l2_pod.csv\n")
    return True, f"{len(uniq)} files, index_l2_pod.csv sha256 {s}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--verify-only", action="store_true")
    a = ap.parse_args()
    assert 1 <= a.workers <= 3
    rows = load_rows()
    need_by_log = {}
    for r in rows:
        need_by_log.setdefault(r["log"], set()).update(rel_of(x) for x in r["frames"].split("|"))
    for f in ("DONE", "FAILED"):
        if os.path.exists(f"{W}/fetch/{f}"):
            os.remove(f"{W}/fetch/{f}")
    plan = json.load(open(f"{W}/fetch/archive_map.json"))["archives"]
    assert sum(len(x["logs"]) for x in plan) == len(need_by_log), "archive map does not cover all logs"
    say(f"START workers={a.workers} archives={len(plan)} logs={len(need_by_log)} files={sum(len(v) for v in need_by_log.values())} verify_only={a.verify_only}")
    bad = []
    if not a.verify_only:
        with ThreadPoolExecutor(max_workers=a.workers) as ex:
            for fut in [ex.submit(do_archive, x, need_by_log) for x in plan]:
                try:
                    n, miss, need = fut.result()
                    if miss:
                        bad.append((n, miss))
                except Exception as e:
                    bad.append(("error", str(e)))
                    say(f"ERROR {e!r}")
    ok, msg = verify_and_index(rows)
    say(f"RESULT ok={ok} {msg} incomplete_archives={bad}")
    open(f"{W}/fetch/{'DONE' if ok and not bad else 'FAILED'}", "w").write(f"{msg}\nincomplete={bad}\n")
    sys.exit(0 if ok and not bad else 1)


if __name__ == "__main__":
    main()
