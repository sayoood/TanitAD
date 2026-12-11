p="C:/Users/Admin/e3video_work/v3/code/dump_heads_r9.py"
s=open(p,encoding="utf-8").read()
def rep(a,b):
    global s
    assert s.count(a)==1,a; s=s.replace(a,b)
rep('def restrict_windows(episodes, max_windows, by: dict, all_rows=False):','def restrict_windows(episodes, max_windows, by: dict, all_rows=False, ws_range=None):')
rep('            out[cid] = wl[:max_windows] if max_windows else wl','''            if ws_range:                   # v3: chunked dump, inclusive [lo, hi] on the banked ws axis (memory bound + resumability)
                wl = [w for w in wl if ws_range[0] <= int(w) <= ws_range[1]]
            out[cid] = wl[:max_windows] if max_windows else wl''')
rep('    ap.add_argument("--save-logits"','    ap.add_argument("--ws-range", default=None, help="v3: lo:hi inclusive window-origin range (chunked dump)")\n    ap.add_argument("--save-logits"')
rep('wins = restrict_windows(eps, a.max_windows, by, a.all_rows)','wins = restrict_windows(eps, a.max_windows, by, a.all_rows, tuple(int(x) for x in a.ws_range.split(":")) if a.ws_range else None)')
open(p,"w",encoding="utf-8",newline="\n").write(s)
