import sys
base = "E:/Projects/TanitAD-artifacts/vdactrk/tmp/b23/"
s = open(base + "trk_dump.py", encoding="utf-8").read()


def rep(txt, a, b):
    assert a in txt, "missing: " + a[:60]
    return txt.replace(a, b)


s = rep(s, '''PROPOSALS = "F:/TanitAD_p6read_work/pass2/proposals_p6final.npz"
TABLE = "F:/tanitad_scratch/selq2read/table_p6final_c.npz"
TABLE_SHA_PREFIX = "3bda2080"''', '''PROPOSALS = "E:/Projects/TanitAD/data/refe_navtest/seams/stage2_p5c_c1.proposals.npz"  # C1 navtest planned proposals [12146,64,8,3]
TABLE_GLOB = ["E:/Projects/TanitAD-artifacts/scorer_gym_20261107/p5c_next/propscore/full_C1_s0of2.jsonl",
              "E:/Projects/TanitAD-artifacts/scorer_gym_20261107/p5c_next/propscore/full_C1_s1of2.jsonl"]  # tr.dac per proposal''')
s = rep(s, '''DAC_COL = 1  # MultiMetricIndex.DRIVABLE_AREA; table 'sub' [N,64,6], col 1 == DAC
''', '''

def load_table(tokens):
    """C1 propscore table -> (logs, dac[N,64]) in the order of `tokens` (the proposals npz order).
    tr.dac is NAVSIM's DAC on the tracked states (the quantity G0-TRK-C1 must reproduce)."""
    import json
    rec = {}
    for f in TABLE_GLOB:
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                r = json.loads(line)
                assert r["token"] not in rec, "duplicate token " + r["token"]
                rec[r["token"]] = (r["log"], np.asarray(r["tr"]["dac"], dtype=np.float64))
    assert set(rec) == set(tokens) and len(rec) == len(tokens), f"table/proposal token sets differ {len(rec)} vs {len(tokens)}"
    logs = [rec[t][0] for t in tokens]
    dac = np.stack([rec[t][1] for t in tokens])
    assert dac.shape == (len(tokens), 64)
    return logs, dac
''')
s = rep(s, '''    tab = np.load(TABLE, allow_pickle=True)
    prp = np.load(PROPOSALS, allow_pickle=True)
    tok = [str(t) for t in tab["token"]]
    assert [str(t) for t in prp["token"]] == tok, "proposal/table token order differ"
    logs = [str(l) for l in tab["log"]]
    sub = tab["sub"]
''', '''    prp = np.load(PROPOSALS, allow_pickle=True)
    tok = [str(t) for t in prp["token"]]
    logs, dac_tab = load_table(tok)
''')
s = rep(s, "ok = int((d0 == sub[i][:, DAC_COL]).sum())", "ok = int((d0 == dac_tab[i]).sum())")
s = rep(s, '"""trk_dump.py -- G0-TRK instrument', '"""trk_dump_c1.py -- G0-TRK-C1 (PREREG_VDAC_TRK B3), adapted from vdac/trk/trk_dump.py (P6 G0-TRK, 777,344/777,344); only the proposal/table inputs differ.\nG0-TRK instrument')
s = rep(s, "d0 (NAVSIM DAC on tracked)", "d0 (NAVSIM DAC on tracked; == C1 table tr.dac)")
open(base + "trk_dump_c1.py", "w", encoding="utf-8").write(s)

v = open(base + "trk_verify.py", encoding="utf-8").read()
v = rep(v, "import trk_dump as T", "import trk_dump_c1 as T")
v = rep(v, '''    tab = np.load(T.TABLE, allow_pickle=True)
    table_sha = T.sha_file(T.TABLE)
    assert table_sha.startswith(T.TABLE_SHA_PREFIX), f"table sha {table_sha}"
    tok = [str(t) for t in tab["token"]]
    N = len(tok)
    sub = tab["sub"]
''', '''    prp = np.load(T.PROPOSALS, allow_pickle=True)
    table_sha = {"proposals_sha256": T.sha_file(T.PROPOSALS), **{Path(f).name: T.sha_file(f) for f in T.TABLE_GLOB}}
    tok = [str(t) for t in prp["token"]]
    N = len(tok)
    _logs, dac_tab = T.load_table(tok)
''')
v = rep(v, "tdac = sub[idx][:, :, T.DAC_COL]", "tdac = dac_tab[idx]")
v = rep(v, "- table sha256 {table_sha};", "- table/proposal sha256 {table_sha};")
v = rep(v, 'ap.add_argument("--partial", action="store_true")', 'ap.add_argument("--partial", action="store_true")\n    ap.add_argument("--trk20", default="")')
v = rep(v, "    # ---- G0-TRK-DET", '''    # ---- 0.2 s subsample (state index 2(i+1)) vs trk20 of the banked TRK dump (t0 rear-axle frame; heading on the planned branch)
    res["trk20_check"] = {"skipped": True}
    if a.trk20:
        z = np.load(a.trk20, allow_pickle=True)
        assert [str(t) for t in z["token"]] == tok, "trk20 token order differs"
        t20 = z["trk20"][idx].astype(np.float64)  # [n,64,20,3]
        mine = D["trk_xyh"][:, :, 2::2, :]
        o = D["origin"]
        d = mine[..., :2] - o[:, None, None, :2]
        ch, sh = np.cos(o[:, 2])[:, None, None], np.sin(o[:, 2])[:, None, None]
        xe = d[..., 0] * ch + d[..., 1] * sh
        ye = -d[..., 0] * sh + d[..., 1] * ch
        dx = np.maximum(np.abs(xe - t20[..., 0]), np.abs(ye - t20[..., 1]))
        h_ego = mine[..., 2] - o[:, None, None, 2]
        dh = np.abs(np.arctan2(np.sin(t20[..., 2] - h_ego), np.cos(t20[..., 2] - h_ego)))
        res["trk20_check"] = {"skipped": False, "n_tokens": int(len(idx)), "max_abs_diff_xy_m": float(dx.max()),
                              "share_xy_diff_gt_1e-4": float((dx > 1e-4).mean()), "max_abs_diff_heading_rad_mod_2pi": float(dh.max()),
                              "note": "trk20 is float32 (rel. eps ~6e-8 * |x|<=~100 m => ~1e-5 m); heading compared modulo 2pi"}

    # ---- G0-TRK-DET''')
v = rep(v, "- tracked-corner array sha256", '- trk20 check (0.2 s subsample vs banked trk_c1.npz): {res["trk20_check"]}\n- tracked-corner array sha256')
v = rep(v, '"""trk_verify.py -- G0-TRK,', '"""trk_verify_c1.py (PREREG_VDAC_TRK B3) -- G0-TRK-C1,')
v = rep(v, "trk_verify.py --full DIR", "trk_verify_c1.py --full DIR")
open(base + "trk_verify_c1.py", "w", encoding="utf-8").write(v)
print("ok")
