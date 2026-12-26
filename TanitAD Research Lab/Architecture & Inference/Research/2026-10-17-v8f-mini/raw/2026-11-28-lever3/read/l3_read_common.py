"""l3_read_common.py -- shared constants of the LEVER3 read package (card PREREG_V8F_LEVER3_V2, Amendment 3 "the read inputs, named by content").
Amendment 3 rule: every rollout passes exactly the seven inputs of INPUTS; before the first rollout `check_inputs()` re-hashes them and REFUSES on any difference.
Reads on the dev box, CPU.  Nothing here trains or rolls out.
  python l3_read_common.py            -> check_inputs() on the real inputs (prints PASS/REFUSED, rc 0/2)
  python l3_read_common.py --quick    -> same, but the 141 clips are checked by size only (never a substitute for the pre-rollout check)
"""
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
L3 = os.path.dirname(HERE).replace("\\", "/")                       # .../rollhist/lever3
PY = os.environ.get("L3_PY", "C:/Users/Admin/venvs/tanitad/Scripts/python.exe")
RH_READ = "F:/TanitAD-scratch/rollhist/read"                         # the RH read package (read-only reference: tree, wrappers, frozen readers)
TREE = RH_READ + "/tree"                                             # tool v8f_t1_eval.py sha 61e140ed (the card ADD139 tree)
ART = "E:/Projects/TanitAD-artifacts"
EVAL_CACHE = ART + "/sfresh_inputs/cache"                            # --eval-cache argument; the eval clips live in EVAL_CACHE/eval
EVAL_DIR = EVAL_CACHE + "/eval"
IDENTITY = L3 + "/build/EVAL_CACHE_IDENTITY.json"

# AM3 table: name -> (dev-box path, sha256).  The clips row is the clip digest (sha256 over the sorted lines "<clip> <sha256>\n").
INPUTS = {
    "eval_manifest": (EVAL_DIR + "/manifest.jsonl", "78631f832d73afdb2d68794bdad1d3649f694d528565486fcb2ef60afaff202d"),
    "eval_meta": (EVAL_DIR + "/meta.json", "e7144a583d02ea3657984ee2ccce60d8a7af8e5967cac36280286b6e278daab8"),
    "eval_clips": (EVAL_DIR + "/clips", "48113048e70c0ab5723e7f81e3d81b691dff18d7146bf3b67ef8f8701848905f"),
    "tracks": (ART + "/sfresh_inputs/inputs/native_tracks.pt", "1db431f112b1bd7c426073c43c7df5fc75b2a032736c1e2020f02ffb118669e7"),
    "eval_grid": ("F:/TanitAD-scratch/strat1/read/inputs/eval_grid_windows.json", "659c3b65e364ea5de87a4e17d076eba5645df95cdcf39d8abc08caab1b2d594c"),
    "eval_join": ("F:/TanitAD-scratch/strat1/read/inputs/join_eval141.npz", "f0ea722f59c1a4d8ba81ce7f9b204dd3a28950fc1c16778f63c2962786e5206a"),
    "grid_p30": (L3 + "/read_inputs/grid_p30.json", "0a59f173b88c77ad3c1710f52d3fe391592375f48b88c0bc8328b76b29811adc"),
}
N_CLIPS = 141
# The reader-form inputs (not AM3 inputs; pinned by the box-2 queue of card ADD145/ADD147 and re-hashed by l3_roll.check_form_inputs)
FORM_PINS = {   # name -> (path under HERE/inputs, sha256)
    "wrapper_rzgfh": ("build/v8f_t1_eval_reader_rule_rzgfh.py", "373ffe72f2655c35d8c5033867cc5b37268ece2eb21a41d5d865fb8dcbb517b9"),
    "wrapper_rzgfhq": ("build/v8f_t1_eval_reader_rule_rzgfhq.py", "92a8034cc0f7b0d232a6f18a5b8d1f03cbb3f3776b6b23384c5766ef04f27b12"),
    "dist_rule_fc": ("build/dist_rule_fc.py", "7102670fe18165b5b82d7170a5fc1511f2bf1cbe63ab63a05ec0f8b749073a0d"),
    "reader_TK16_s0": ("lr16/TK16_s0/ckpt_last.pt", "6fa4ab461fc254aa21220fa6ad568cea66f93043d2d9a5f1c12a30723256f401"),   # sha equal to box 2 Get-FileHash (MEASURED 2026-11-29, read-only)
    "reader_TK16_s1": ("lr16/TK16_s1/ckpt_last.pt", "ac23087554a6ceff9a8357fc4767bb0b4619f297fa15008565559658f3ad26a7"),
    "qmap_s0_q50": ("qmap/QMAP_LR16_s0_q50.json", "27e3e2c30b9b5a9ed9ffed899db930f20e48c3349ea91f0dc2e3ea517319adf6"),
    "qmap_s1_q50": ("qmap/QMAP_LR16_s1_q50.json", "c16a4dc929720b68ec41b9bdadf593f2ac92eb728933fbdd32c575a431406eeb"),
}
TOOL_SHA = "61e140edb9da01acbbba4eef81e74bbb68b57e2ff31842e05958759446d97397"   # tree/stack/scripts/v8f_t1_eval.py
ARMS = ("D3K_s0", "D3K_s1", "D9K_s0", "D9K_s1")
READER_SEED = {0: 0, 1: 1}                                            # arm seed m -> reader TK16_s<m> and map QMAP_LR16_s<m>_q50 (card ADD145 section 2, row j)


def sha256_file(p, n=1 << 22):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(n), b""):
            h.update(b)
    return h.hexdigest()


def clip_check(path, row):
    """one clip against its manifest row: size and md5; returns (ok, sha256, why)"""
    if not os.path.isfile(path) or os.path.getsize(path) != row["bytes"]:
        return False, None, "missing or size differs"
    m, s = hashlib.md5(), hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            m.update(b)
            s.update(b)
    if m.hexdigest() != row["md5"]:
        return False, None, "md5 differs from manifest"
    return True, s.hexdigest(), ""


def clip_digest(sha_by_clip):
    return hashlib.sha256("".join(f"{c} {sha_by_clip[c]}\n" for c in sorted(sha_by_clip)).encode()).hexdigest()


def check_inputs(paths=None, quick=False, clip_dir=None):
    """Re-hash the seven AM3 inputs.  paths: optional {name: path} overrides (tests plant a modified copy here).  clip_dir: override of the clips folder (its manifest is read from paths['eval_manifest']).
    Returns {"ok": bool, "rows": {...}, "bad": [..]}.  Never raises on a difference: the caller (`require_inputs`) refuses."""
    P = {k: v[0] for k, v in INPUTS.items()}
    P.update(paths or {})
    rows, bad = {}, []
    for k, (_, want) in INPUTS.items():
        if k == "eval_clips":
            continue
        if not os.path.isfile(P[k]):
            rows[k] = {"path": P[k], "ok": False, "why": "missing"}
            bad.append(f"{k}: missing")
            continue
        got = sha256_file(P[k])
        rows[k] = {"path": P[k], "sha256": got, "ok": got == want}
        if got != want:
            bad.append(f"{k}: sha256 {got[:12]} differs from {want[:12]}")
    # clips: size + md5 against the manifest rows, per-clip sha256, digest against the AM3 digest
    cdir = clip_dir or (os.path.dirname(P["eval_manifest"]) + "/clips" if "eval_manifest" in (paths or {}) else INPUTS["eval_clips"][0])
    mf = P["eval_manifest"]
    sha, cbad = {}, []
    mrows = []
    if os.path.isfile(mf):
        try:
            mrows = [json.loads(x) for x in open(mf, encoding="utf-8") if x.strip()]
        except (ValueError, UnicodeDecodeError):
            cbad.append("manifest unreadable (a changed manifest is refused by its sha256 above)")
    if mrows:
        if len(mrows) != N_CLIPS:
            cbad.append(f"manifest has {len(mrows)} rows, expected {N_CLIPS}")
        for r in mrows:
            p = f"{cdir}/{os.path.basename(r['file'])}"
            if quick:
                if not os.path.isfile(p) or os.path.getsize(p) != r["bytes"]:
                    cbad.append(f"{r['clip']}: missing or size differs")
                continue
            ok, s, why = clip_check(p, r)
            if ok:
                sha[r["clip"]] = s
            else:
                cbad.append(f"{r['clip']}: {why}")
    else:
        cbad.append("manifest missing")
    dg = None if quick else (clip_digest(sha) if not cbad else None)
    ok_clips = (not cbad) and (quick or dg == INPUTS["eval_clips"][1])
    rows["eval_clips"] = {"path": cdir, "n_ok": len(sha), "digest": dg, "ok": ok_clips, "quick_size_only": quick}
    if cbad:
        bad += [f"eval_clips: {x}" for x in cbad[:10]]
    elif not ok_clips:
        bad.append(f"eval_clips: digest {str(dg)[:12]} differs from {INPUTS['eval_clips'][1][:12]}")
    return {"ok": not bad, "rows": rows, "bad": bad}


def require_inputs(**kw):
    """the Amendment 3 refusal: raise SystemExit(2) on any difference"""
    r = check_inputs(**kw)
    if not r["ok"]:
        raise SystemExit("REFUSED (Amendment 3): " + "; ".join(r["bad"]))
    return r


def identity_record_matches():
    """cross-check of the AM3 table against the banked EVAL_CACHE_IDENTITY.json (build agent's record)"""
    d = json.load(open(IDENTITY, encoding="utf-8"))
    return (d.get("manifest_sha256") == INPUTS["eval_manifest"][1] and d.get("meta_sha256") == INPUTS["eval_meta"][1]
            and d.get("clip_digest_sha256") == INPUTS["eval_clips"][1] and d.get("verdict", "PASS") in ("PASS", None) and d.get("n_ok") == N_CLIPS
            and clip_digest(d["clips"]) == INPUTS["eval_clips"][1])


if __name__ == "__main__":
    q = "--quick" in sys.argv
    r = check_inputs(quick=q)
    print(json.dumps({k: v for k, v in r.items()}, indent=1))
    print("PASS" if r["ok"] else "REFUSED")
    sys.exit(0 if r["ok"] else 2)
