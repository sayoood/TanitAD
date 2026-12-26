"""mk_day_manifest.py FULL_MANIFEST STRATA_JSON OUT_DIR -- card ADD194: the urban-only TRAIN manifest (highway and intersection held out).
Train set = the HIERREP train set (full manifest minus clips 540:600 of the sha12 order, as --exclude 540:600 does)
minus every clip whose road_class is not 'urban'. Control c1: the 4,512-clip set must hash to the train_sha256 that
box-2 M2b_s0 recorded (37f4f9ee...). Writes OUT_DIR/manifest.jsonl (the kept lines, file order) and OUT_DIR/urban_set.json."""
import hashlib, json, sys


def sha12(c):
    return hashlib.sha256(c.encode("utf-8")).hexdigest()[:12]


def set_sha(clips):
    return hashlib.sha256(chr(10).join(sorted(clips, key=sha12)).encode("utf-8")).hexdigest()


def main(full, strata, out):
    lines = [ln for ln in open(full, encoding="utf-8") if ln.strip()]
    ents = {}
    for ln in lines:
        ents[json.loads(ln)["clip"]] = ln
    allc = list(ents)
    excl = set(sorted(allc, key=sha12)[540:600])
    base = [c for c in allc if c not in excl]
    s = json.load(open(strata, encoding="utf-8"))
    rows = s if isinstance(s, list) else next(v for v in s.values() if isinstance(v, list))
    dn = {r["clip_id"]: r.get("road_class") for r in rows}
    miss = [c for c in base if not dn.get(c)]
    day = [c for c in base if dn.get(c) == "urban"]
    night = [c for c in base if dn.get(c) in ("highway", "intersection")]
    keep = set(day)
    seen, outl = set(), []
    for ln in lines:                      # keep file order; the last line per clip wins in read_manifest, so keep only that line
        c = json.loads(ln)["clip"]
        if c in keep and ents[c] is ln and c not in seen:
            outl.append(ln); seen.add(c)
    open(f"{out}/manifest.jsonl", "w", encoding="utf-8", newline="").writelines(outl)
    rec = {"card": "ADD194", "n_full": len(allc), "n_excluded_540_600": len(excl), "n_base": len(base),
           "base_sha256": set_sha(base), "c1_base_equals_M2b_s0_train_sha256": set_sha(base) == "37f4f9ee468e0872134074a82d63c2915458596fdbcf3d0fcf5b09f1fe0d8cc1",
           "n_urban": len(day), "n_heldout_removed": len(night), "n_missing_field": len(miss), "missing": miss,
           "urban_train_sha256": set_sha(day), "n_manifest_lines": len(outl),
           "manifest_sha256": hashlib.sha256(open(f"{out}/manifest.jsonl", "rb").read()).hexdigest()}
    json.dump(rec, open(f"{out}/urban_set.json", "w"), indent=1)
    json.dump(sorted(day, key=sha12), open(f"{out}/urban_clips.json", "w"))
    print(json.dumps({k: v for k, v in rec.items() if k != "missing"}, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:4])
