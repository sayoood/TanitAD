"""Merge the read chain's EXTERNAL.json with the confirm step's external_ctrl_t.json into ONE --external file for `vagt_check_run.py read`.
Format (vagt_check_run.py l.1061-1067: ext = flat {control name: "PASS"|"FAIL"}; every value is compared with "PASS"):
  EXTERNAL.json (extras.py external) = {"CTRL-ID": "PASS", ...};  external_ctrl_t.json (vagt_confirm.py l.314-317) = {"CTRL-T": "PASS"|"FAIL"} or {} (PARTIAL/PENDING omitted).
The merged file stays FLAT (a provenance key inside it would be read as a non-PASS control), so the two input sha256s go to <out>.provenance.json.
A key present in both with a DIFFERENT value is refused (exit 2); equal values are accepted. Non-dict or non-string values are refused."""
import argparse
import hashlib
import json
import sys
from pathlib import Path


def sha256_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def merge(a_path, b_path, out_path):
    a, b = json.loads(Path(a_path).read_text(encoding="utf-8")), json.loads(Path(b_path).read_text(encoding="utf-8"))
    for n, d in (("a", a), ("b", b)):
        if not isinstance(d, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in d.items()):
            raise SystemExit(f"merge_external: input {n} is not a flat {{str: str}} object")
    clash = sorted(k for k in a.keys() & b.keys() if a[k] != b[k])
    if clash:
        raise SystemExit("merge_external: REFUSED key collision with different values: " + "; ".join(f"{k}: {a[k]!r} vs {b[k]!r}" for k in clash))
    m = {**a, **b}
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(m, indent=1), encoding="utf-8")
    prov = {"tool": "merge_external/1", "a": str(a_path), "a_sha256": sha256_file(a_path), "b": str(b_path), "b_sha256": sha256_file(b_path),
            "out": str(out), "out_sha256": sha256_file(out), "n_keys": len(m), "shared_equal_keys": sorted(a.keys() & b.keys())}
    Path(str(out) + ".provenance.json").write_text(json.dumps(prov, indent=1), encoding="utf-8")
    return m, prov


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", required=True, help="EXTERNAL.json (read chain)")
    ap.add_argument("--b", required=True, help="confirm/external_ctrl_t.json")
    ap.add_argument("--out", required=True)
    x = ap.parse_args(argv)
    _, prov = merge(x.a, x.b, x.out)
    print("ZZMERGE_EXTERNAL", json.dumps({k: prov[k] for k in ("a_sha256", "b_sha256", "out_sha256", "n_keys")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
