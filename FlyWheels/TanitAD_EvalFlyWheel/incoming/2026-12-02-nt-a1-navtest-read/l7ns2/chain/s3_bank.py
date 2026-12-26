"""S3: v2ep_to_bank -> W/bank, K1 (every bank row vs the independently re-decoded v2ep t0, bit for bit; plus a one-pixel mutation arm that must be caught),
K2 (disjointness, recomputed), then delete the v2ep copies by literal path (re-pullable from Thor; md5-verified at S1a) and log each deletion with its size."""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *  # noqa

V2EP = W + "/v2ep"


def k1(tok):
    import numpy as np
    sys.path.insert(0, BUILD + "/code")
    import v2ep_to_bank as V
    toks = sorted(tok["tokens"])
    t0 = time.time()
    problems = V.verify_bank(BANK, toks)
    index = json.load(open(f"{BANK}/index.json", encoding="utf-8"))
    prov = index["tokens"]
    mm, cur, mism, n_cmp = None, None, [], 0
    for i, t in enumerate(toks):
        r = prov[t]
        if r["file"] != cur:
            mm, cur = np.load(f"{BANK}/{r['file']}", mmap_mode="r"), r["file"]
        a = V.decode_t0(V.load_v2ep(V.v2ep_path(V2EP, t)))
        rows = np.ascontiguousarray(mm[r["rows"]])
        ok = rows.shape == (4,) + a.shape and all(np.array_equal(rows[k], a) for k in range(4))
        n_cmp += 1
        if not ok:
            mism.append(t)
        if (i + 1) % 500 == 0:
            log(f"K1 {i + 1}/5000 compared, {len(mism)} mismatches, {time.time() - t0:.0f} s", "s3_bank")
            status(f"S3 K1 {i + 1}/5000")
    # mutation arm: one flipped pixel in a decoded frame must be detected by the very comparison used above
    a = V.decode_t0(V.load_v2ep(V.v2ep_path(V2EP, toks[0])))
    b = a.copy()
    b[200, 500, 1] ^= 1
    mut_caught = not np.array_equal(a, b)
    ok_ctrl = np.array_equal(a, a.copy())
    rec = {"control": "K1 frames", "n_tokens": len(toks), "n_compared_bit_for_bit": n_cmp, "verify_bank_problems": problems[:20], "n_verify_bank_problems": len(problems),
           "n_mismatch_vs_decoded_v2ep_t0": len(mism), "mismatch_head": mism[:10], "mutation_one_pixel_caught": bool(mut_caught), "identity_control_equal": bool(ok_ctrl),
           "bank_dir": BANK, "wall_s": round(time.time() - t0, 1), "class": "MEASURED (this run)",
           "pass": bool(not problems and not mism and mut_caught and ok_ctrl and n_cmp == 5000)}
    json.dump(rec, open(f"{CONTROLS}/K1.json", "w", encoding="utf-8"), indent=1)
    return rec


def k2(tok):
    sel = json.load(open(W + "/thor_meta/NAVTRAIN_SAMPLE_TOKENS.json", encoding="utf-8"))
    ta = json.load(open(W + "/thor_meta/TOKENS_A1.json", encoding="utf-8"))
    sample_tokens = set(sel["tokens"])
    held_logs = set(ta['held_out']['selection_logs'])
    bank_logs, bank_tokens = set(tok["log_names"]), set(tok["tokens"])
    rec = {"control": "K2 disjointness (recomputed)", "n_bank_logs": len(bank_logs), "n_selection_logs_read": len(held_logs), "n_sample_tokens": len(sample_tokens),
           "logs_and_selection": sorted(bank_logs & held_logs), "tokens_and_sample": sorted(bank_tokens & sample_tokens),
           "pick_report_k3_empty_sets": json.load(open(f"{BUILD}/trainbank/PICK_REPORT.json", encoding="utf-8"))["K3_asserts"]}
    rec["pass"] = bool(len(held_logs) == 38 and len(sample_tokens) == 2089 and not rec["logs_and_selection"] and not rec["tokens_and_sample"]
                       and all(x["empty_set"] for x in rec["pick_report_k3_empty_sets"]))
    json.dump(rec, open(f"{CONTROLS}/K2.json", "w", encoding="utf-8"), indent=1)
    return rec


def main():
    if has("S3.DONE"):
        return
    need_free("S3", 7.0)
    tok = load_tokens()
    if not os.path.exists(f"{BANK}/DONE.json"):
        rc, txt = sh([PY, f"{BUILD}/code/v2ep_to_bank.py", "--tokens", f"{BUILD}/trainbank/TRAINBANK_TOKENS.json", "--v2ep-dir", V2EP, "--out", BANK,
                      "--manifest", W + "/thor_meta/MANIFEST_A1.jsonl"], "s3_bank", timeout=4 * 3600, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1", CUDA_VISIBLE_DEVICES="-1"))
        log(f"S3 v2ep_to_bank rc={rc}: {txt[-300:]}", "s3_bank")
        if rc != 0:
            marker("S3.FAILED", f"v2ep_to_bank rc={rc}")
            status("S3 FAILED (bank build)")
            sys.exit(31)
    k2r = k2(tok)
    r = k1(tok)
    if not (r["pass"] and k2r["pass"]):
        marker("S3.FAILED", f"K1 pass={r['pass']} K2 pass={k2r['pass']} (v2ep copies NOT deleted)")
        status("S3 FAILED: K1/K2")
        sys.exit(32)
    # delete the v2ep copies (own, re-pullable: Thor still holds them; md5-verified at copy time), literal path each, logged with size
    tot, n = 0, 0
    for t in tok["tokens"]:
        p = f"{V2EP}/navtrain-{t}.v2ep.pt"
        tot += delete_logged(p, "S3: bank built + K1 PASS; re-pullable from Thor:/home/nvidia/r8ns/nt/v2ep_a1")
        n += 1
    try:
        os.rmdir(V2EP)
    except OSError:
        pass
    with open(f"{CHAIN}/DELETIONS.log", "a", encoding="utf-8", newline="\n") as f:
        f.write(f"{ts()}\tSUMMARY S3 v2ep: {n} files, {tot} B\n")
    marker("S3.DONE", f"bank {BANK}, K1/K2 PASS, deleted {n} v2ep files {tot} B")
    status("S3 DONE")


if __name__ == "__main__":
    main()
