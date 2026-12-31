"""S2: AgentInputs export for the 5,000 bank tokens (kit's exporter route: export_navtrain_inputs.py in the navsim-crun venv, v1.1 devkit tree).
Output W/inputs/bank_inputs.json.gz + manifest.json. Idempotent: an existing non-refused export is accepted after the checks below."""
import gzip
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *  # noqa

OUT = W + "/inputs/bank_inputs.json.gz"
MAN = W + "/inputs/manifest.json"


def main():
    if has("S2.DONE"):
        return
    need_free("S2", 1.0)
    os.makedirs(W + "/inputs", exist_ok=True)
    tok = load_tokens()
    if not os.path.exists(OUT):
        cmd = [NSPY, f"{VENDOR}/export_navtrain_inputs.py", "--sample", f"{BUILD}/trainbank/TRAINBANK_TOKENS.json",
               "--logs-root", W + "/openscene/navsim_logs/trainval", "--navsim-tree", V11, "--w3-code", f"{BUILD}/code/w3_ef",
               "--split", "navtrain", "--out", OUT, "--manifest", MAN]
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
        rc, txt = sh(cmd, "s2_export", timeout=3 * 3600, env=env, cwd=VENDOR)
        log(f"S2 export rc={rc}: {txt[-300:]}", "s2_export")
        if rc != 0:
            marker("S2.FAILED", f"export rc={rc}")
            status("S2 FAILED")
            sys.exit(21)
    man = json.load(open(MAN, encoding="utf-8"))
    d = json.load(gzip.open(OUT, "rt", encoding="utf-8"))
    problems = []
    if man.get("refused"):
        problems.append("manifest refused")
    if d["n_tokens"] != 5000 or man.get("n_tokens") != 5000:
        problems.append(f"n_tokens {d['n_tokens']}")
    if d.get("n_missing_vs_sample") != 0 or d.get("n_unexpected_vs_sample") != 0:
        problems.append(f"missing {d.get('n_missing_vs_sample')} unexpected {d.get('n_unexpected_vs_sample')}")
    if set(d["tokens"] if isinstance(d["tokens"], list) else d["tokens"].keys()) != set(tok["tokens"]):
        problems.append("token set != TRAINBANK_TOKENS")
    # scene filter must equal the sample's (same exporter, same defaults)
    sp = W + "/sample/inputs/navtrain_sample_inputs.json.gz"
    sf_note = "sample inputs not yet present"
    if os.path.exists(sp):
        ds = json.load(gzip.open(sp, "rt", encoding="utf-8"))
        sf_note = {"bank": d["scene_filter"], "sample": ds["scene_filter"]}
        if d["scene_filter"] != ds["scene_filter"]:
            problems.append(f"scene_filter differs from the sample's: {sf_note}")
    rec = {"control": "S2 export audit", "n_tokens": d["n_tokens"], "n_logs": d["n_logs"], "fingerprint_unique": d["fingerprint_unique"],
           "n_fingerprint_collision_groups": len(d["fingerprint_collisions"]), "scene_filter": sf_note, "bytes": man.get("bytes"),
           "sha256": man.get("sha256"), "problems": problems, "pass": not problems}
    json.dump(rec, open(f"{CONTROLS}/S2_export.json", "w", encoding="utf-8"), indent=1)
    if problems:
        marker("S2.FAILED", "; ".join(problems)[:300])
        status("S2 FAILED: " + "; ".join(problems)[:200])
        sys.exit(22)
    marker("S2.DONE", f"5000 tokens, sha256 {man.get('sha256')}")
    status("S2 DONE")


if __name__ == "__main__":
    main()
