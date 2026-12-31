"""A small stand-in for one OpenScene archive: the pictures (all 8 cameras as they come) of the first recordings in navtrain part 1 (current + history), in OpenScene's folder layout. Reads the two files, changes nothing."""
import io, json, os, sys, tarfile, time
D = "E:/tanitad-archive/navtrain_dl_thor/navtrain_%s_1.tgz"; O = "F:/TanitAD-scratch/hact/w13/standin.tgz"; want = json.load(open("F:/TanitAD-scratch/hact/w13/standin_logs.json")); t0 = time.time(); n = {}
with tarfile.open(O + ".part", "w:gz", compresslevel=1) as o:
    for part in ("history", "current"):
        with tarfile.open(D % part, "r|gz") as t:
            for m in t:
                if not m.isfile() or not m.name.endswith(".jpg"): continue
                log, cam, f = m.name.split("/")[-3:]
                if log > max(want): break                      # the recordings lie in the order of their names
                if log not in want: continue
                d = t.extractfile(m).read(); i = tarfile.TarInfo(f"openscene-v1.1/sensor_blobs/trainval/{log}/{cam}/{f}"); i.size = len(d); o.addfile(i, io.BytesIO(d)); n[(part, log)] = n.get((part, log), 0) + 1
        print(part, round(time.time() - t0), "s", {k[1]: v for k, v in n.items() if k[0] == part}, flush=True)
os.replace(O + ".part", O); print("ZZSTANDIN", os.path.getsize(O) / 1e6, "MB")
