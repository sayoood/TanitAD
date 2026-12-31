import re,sys
p="C:/Users/Admin/e3video_work/v3/code/dump_heads_r9.py"
s=open(p,encoding="utf-8").read()
def rep(a,b,cnt=1):
    global s
    assert s.count(a)==cnt,(a,s.count(a)); s=s.replace(a,b)
# 1 restrict_windows: all rows
rep('''def restrict_windows(episodes, max_windows, by: dict):''','''def restrict_windows(episodes, max_windows, by: dict, all_rows=False):''')
rep('''            out[cid] = list(ws)[:max_windows] if max_windows else list(ws)
    return out''','''            wl = list(ws)
            if all_rows and wl:            # v3: EVERY raw row from the first banked window to the last (10 Hz), not the stride-5 subset
                wl = list(range(int(min(wl)), int(max(wl)) + 1))
            out[cid] = wl[:max_windows] if max_windows else wl
    return out''')
rep('''    ap.add_argument("--save-logits", action="store_true")''','''    ap.add_argument("--all-rows", action="store_true", help="v3: every raw row between the first and last banked window (10 Hz); feed parity is run on the banked stride-5 subset, the rest gets the independent v9 lookup only")
    ap.add_argument("--save-logits", action="store_true")''')
rep('wins = restrict_windows(eps, a.max_windows, by)','wins = restrict_windows(eps, a.max_windows, by, a.all_rows)')
# 2 control: skip windows absent from banked
rep('''                if i is None:
                    raise SystemExit(f"[dump_heads] CONTROL FAILED: window ({ci}, ws {r['key'][1] + WS_OFFSET}) is not in the banked dump")
''','''                if i is None:
                    if a.all_rows:
                        ctl["n_not_in_banked"] = ctl.get("n_not_in_banked", 0) + 1     # v3: off-stride rows have no banked counterpart; recorded, not a failure
                        continue
                    raise SystemExit(f"[dump_heads] CONTROL FAILED: window ({ci}, ws {r['key'][1] + WS_OFFSET}) is not in the banked dump")
''')
# 3 parity split
rep('''        parity = F.check_feed_parity(F.rows_from_heads(out_dir, by), banked / "dump_s0", a.v9, a.v9_md5, f"heads vs {a.banked_tree}/dump_s0")''','''        all_r = F.rows_from_heads(out_dir, by)
        if a.all_rows:
            bk = {(int(c), int(w)) for c, w in zip(np.load(ex_p)["clip_index"], np.load(ex_p)["ws"])}
            on = [x for x in all_r if (x["episode_index"], x["ws"]) in bk]
            off = [x for x in all_r if (x["episode_index"], x["ws"]) not in bk]
            parity = F.check_feed_parity(on, banked / "dump_s0", a.v9, a.v9_md5, f"heads (banked stride subset, {len(on)} rows) vs {a.banked_tree}/dump_s0")
            parity["offstride_v9_only"] = F.check_v9_only(off, banked / "dump_s0", a.v9, a.v9_md5) if off else {"status": "NO ROWS"}
            parity["provenance"] = {"n_rows": len(all_r), "n_pf_and_v9": len(on), "n_v9_only": len(off)}
        else:
            parity = F.check_feed_parity(all_r, banked / "dump_s0", a.v9, a.v9_md5, f"heads vs {a.banked_tree}/dump_s0")''')
# parity sys.exit check should include offstride
rep('''    if banked_feed["mode"] == F.NAV_FEED_PF and parity["status"] not in ("PASS", "INCONCLUSIVE"):''','''    if a.all_rows and parity.get("offstride_v9_only", {}).get("status") not in ("PASS", "NO ROWS"):
        print("[dump_heads] OFF-STRIDE v9 check not PASS:", json.dumps(parity.get("offstride_v9_only"), default=str)[:600], flush=True)
        sys.exit(5)
    if banked_feed["mode"] == F.NAV_FEED_PF and parity["status"] not in ("PASS", "INCONCLUSIVE"):''')
# 4 per-row provenance into npz (feed_ref)
rep('''        for k in rows[0]:
            if k in ("key",''','''        if a.all_rows and banked_feed["mode"] == F.NAV_FEED_PF and ex_p.exists():
            _bk = {(int(c), int(w)) for c, w in zip(np.load(ex_p)["clip_index"], np.load(ex_p)["ws"])}
            d["feed_ref"] = np.array([2 if (ci, int(w)) in _bk else 1 for w in d["ws"]], np.int8)   # 2 = pf battery sidecar + v9; 1 = independent v9 lookup only
        for k in rows[0]:
            if k in ("key",''')
open(p,"w",encoding="utf-8",newline="\n").write(s)
