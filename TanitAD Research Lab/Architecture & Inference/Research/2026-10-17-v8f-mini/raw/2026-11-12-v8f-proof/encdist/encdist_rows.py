"""encdist_rows.py -- card ADD175 section 4: builds the read rows' EGO / label tables EXACTLY as ADD173 stage 2 did, by calling s2_box2.build() (unedited) with only its paths re-pointed.

  python -I encdist_rows.py --s2-dir DIR_WITH_s2_box2.py --work WORK --cache-root D:/tanitad/cache_full/train
WORK must hold S2_SEL.npz, manifest.jsonl (the cache manifest, md5 per clip) and ROWS_POOL.npz (ADD171's rows: the reproduction set). Writes ROWS2_{MID,FAR}.npz, LAB2_{MID,FAR}.npz,
PULL2.json (kM2: md5 of every pulled clip vs the manifest; kE2: finite EGO, ADD171's rows reproduced exactly) and the CACHED tokens DEP2_{MID,FAR}.f16 / DEP_REPRO.f16 (the same
files ADD173 stage 2 read; they are the cache reference of i0 and are deleted with the work dir when the card closes). Box 2 (cache_full/train lives there). No GPU.
"""
import argparse, os, sys
sys.dont_write_bytecode = True


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--s2-dir", required=True); ap.add_argument("--work", required=True); ap.add_argument("--cache-root", required=True)
    a = ap.parse_args(argv)
    sys.path.insert(0, a.s2_dir)
    import s2_box2 as S  # noqa: E402  (ADD173 stage 2, unedited)
    S.W, S.CLIPS = a.work, a.cache_root
    km = S.build()
    print("kM2", km["PASS"], "kE2", km["kE2"]["PASS"])
    return 0 if (km["PASS"] and km["kE2"]["PASS"]) else 5


if __name__ == "__main__":
    sys.exit(main())
