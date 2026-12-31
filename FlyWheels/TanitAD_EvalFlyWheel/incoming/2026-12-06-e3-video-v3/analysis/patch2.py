p="C:/Users/Admin/e3video_work/v3/code/dump_heads_r9.py"
s=open(p,encoding="utf-8").read()
a="    written = []\n    for ci, rows in sorted(byc.items()):"
assert s.count(a)==1
s=s.replace(a,'    ex_p = banked / "dump_s0/refcv6_extras.npz"\n'+a)
open(p,"w",encoding="utf-8",newline="\n").write(s)
p="C:/Users/Admin/e3video_work/v3/code/r8v_feed.py"
s=open(p,encoding="utf-8").read()
s+='''

def check_v9_only(rows: list, pf_dump, v9_path=V9_EVAL, v9_md5=V9_EVAL_MD5) -> dict:
    """v3: rows with NO pf-battery counterpart (off-stride): fed token / known bit / r8_nav == the independent v9 lookup (the same V9 check as check_feed_parity)."""
    FP = _pf_mod("feed_parity_pf")
    r = {"tool": "r8v_feed.check_v9_only", "status": "INCONCLUSIVE", "n_windows": len(rows)}
    try:
        if v9_md5 and FP.md5_file(v9_path) != v9_md5:
            r["error"] = "v9 md5 mismatch"
            return r
        man, P, ids = FP.load_dump(pf_dump)
        off = FP.raw_offset_of(man)
        v9 = FP.V9(v9_path)
        bad = []
        n_unknown = 0
        for x in rows:
            r8 = np.asarray(x["r8_nav"], np.float64).reshape(-1)
            fed, kn = int(x["nav_cmd_fed"]), bool(x["r8_nav_known"])
            sid = ids[x["sha12"]][1] if x["sha12"] in ids else None
            if sid is None:
                bad.append({"ws": x["ws"], "why": "clip not in the pf dump manifest"})
                continue
            e = v9.expected(sid, int(x["ws"]) + off)
            n_unknown += int(not e["known"])
            nz = bool(np.abs(r8).sum() > 0)
            if fed != e["token"] or kn != e["known"] or nz != kn or r8.shape != (6,) or float(np.max(np.abs(r8 - e["fed"]))) > FP.ARGS_TOL:
                bad.append({"ws": x["ws"], "fed": fed, "v9_token": e["token"], "known": kn, "v9_known": e["known"]})
        r.update(n_fail=len(bad), first_failures=bad[:5], n_rows_without_v9_args=n_unknown, status="PASS" if not bad else "FAIL")
    except SystemExit as exc:
        r["error"] = f"SystemExit: {exc}"
    except Exception as exc:      # noqa: BLE001
        r["error"] = f"{type(exc).__name__}: {str(exc)[:300]}"
    return r
'''
open(p,"w",encoding="utf-8",newline="\n").write(s)
