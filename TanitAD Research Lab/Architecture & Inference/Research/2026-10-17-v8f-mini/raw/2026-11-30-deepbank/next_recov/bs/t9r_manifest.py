"""t9r_manifest.py -- sha256 manifest of the B-s read's control files (MM, 2026-12-10), written BEFORE any B-s data.

The B-s read reuses the B-hd read's T9r rollouts and replay records as its control (PREREG_L2_BS C1). This freezes them:
every file under next_recov/bhd/out/t1/I10T9r_* and next_recov/bhd/replay/REC_T9r_s{0,1}.npz, path + size + sha256, and the
manifest's own sha256 over the sorted lines. The BHD files are listed in a second block (beside only: BS - BHD).
  python -I t9r_manifest.py write  -> bs/T9R_CONTROL_MANIFEST.json (refuses to overwrite)
  python -I t9r_manifest.py check  -> recomputes and compares; rc 0 equal, rc 1 differ
"""
import hashlib, json, os, sys, time

BHD = "F:/TanitAD-scratch/rollhist/deepbank/next_recov/bhd"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "T9R_CONTROL_MANIFEST.json").replace("\\", "/")


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def files_of(kind):
    fs = []
    for d in sorted(os.listdir(BHD + "/out/t1")):
        if d.startswith(f"I10{kind}_"):
            for dp, dn, fn in os.walk(f"{BHD}/out/t1/{d}"):
                dn.sort()
                for f in sorted(fn):
                    fs.append(os.path.join(dp, f).replace("\\", "/"))
    fs += [f"{BHD}/replay/REC_{kind}_s{k}.npz" for k in (0, 1)]
    return fs


def block(kind):
    rows = [{"path": p[len(BHD) + 1:], "size": os.path.getsize(p), "sha256": sha(p)} for p in files_of(kind)]
    lines = "\n".join(f"{r['sha256']}  {r['size']}  {r['path']}" for r in rows) + "\n"
    return {"n_files": len(rows), "total_bytes": sum(r["size"] for r in rows), "block_sha256": hashlib.sha256(lines.encode()).hexdigest(), "files": rows}


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "check"
    cur = {"T9r": block("T9r"), "BHD": block("BHD")}
    if mode == "write":
        if os.path.exists(OUT):
            print("REFUSED: exists", OUT)
            return 2
        rec = {"record": "T9R_CONTROL_MANIFEST", "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "root": BHD,
               "note": "T9r = the B-s read's control (gating, PREREG_L2_BS C1); BHD = beside only (BS - BHD)", **cur}
        with open(OUT, "w", encoding="utf-8") as f:
            json.dump(rec, f, indent=1)
        print("WROTE", OUT, "T9r", cur["T9r"]["n_files"], cur["T9r"]["block_sha256"], "BHD", cur["BHD"]["n_files"], cur["BHD"]["block_sha256"])
        return 0
    old = json.load(open(OUT, encoding="utf-8"))
    ok = all(old[k]["block_sha256"] == cur[k]["block_sha256"] for k in ("T9r",))
    print("T9r", "EQUAL" if ok else "DIFFER", old["T9r"]["block_sha256"], cur["T9r"]["block_sha256"],
          "| BHD", "EQUAL" if old["BHD"]["block_sha256"] == cur["BHD"]["block_sha256"] else "DIFFER")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
