import sys
p = sys.argv[1]
s = open(p, encoding="utf-8", newline="").read()
if "\r\n" in s:
    raise SystemExit("CRLF source: refuse")


def rep(old, new, n=1):
    global s
    assert s.count(old) == n, (s.count(old), old[:70])
    s = s.replace(old, new)


rep('''    def __init__(self, *, store, J, ds_log, ds_own, proxy, hmax, tick0_check=True):
        self.store, self.J, self.ds_log, self.ds_own, self.proxy, self.hmax, self.tick0_check = store, J, ds_log, ds_own, proxy, hmax, tick0_check
''', '''    def __init__(self, *, store, J, ds_log, ds_own, proxy, hmax, tick0_check=True, ticks=None):
        self.store, self.J, self.ds_log, self.ds_own, self.proxy, self.hmax, self.tick0_check = store, J, ds_log, ds_own, proxy, hmax, tick0_check
        self.ticks = tuple(G.TICKS) if ticks is None else tuple(ticks)                 # DEEPBANK: --ticks; the default IS G.TICKS (today's bank)
        self.n_roll = H // ROLL["replan_steps"]                                        # the rollout's own tick count (3): tick n_roll is the state AFTER the last commit, which the hook never sees
''')
rep('''        if n in G.TICKS:
            for w, st in enumerate(states):''', '''        if n in self.ticks:
            for w, st in enumerate(states):''')
rep('''        if n == max(G.TICKS):
            raise _Done''', '''        if n == max(self.ticks) and n < self.n_roll:                                   # the last tick the loop reaches: stop before committing it. A tick == n_roll is taken after the loop (rollout_chunk)
            raise _Done''')
rep('''def rollout_chunk(chunk, *, planner, store, tracks, J, ds_log, ds_own, proxy, hmax, device="cpu", tick0_check=True, state_cls=None):''',
    '''def rollout_chunk(chunk, *, planner, store, tracks, J, ds_log, ds_own, proxy, hmax, device="cpu", tick0_check=True, state_cls=None, ticks=None):''')
rep('''    cap = Capture(store=store, J=J, ds_log=ds_log, ds_own=ds_own, proxy=proxy, hmax=hmax, tick0_check=tick0_check)
    try:
        T1.rollout(TwoTickPlanner(planner), states,''', '''    ticks = tuple(G.TICKS) if ticks is None else tuple(ticks)
    cap = Capture(store=store, J=J, ds_log=ds_log, ds_own=ds_own, proxy=proxy, hmax=hmax, tick0_check=tick0_check, ticks=ticks)
    try:
        T1.rollout(TwoTickPlanner(planner, n_forward=max(ticks)), states,''')
rep('''    else:
        raise RuntimeError("the rollout ended without reaching the last bank tick")''', '''    else:
        if max(ticks) != cap.n_roll:
            raise RuntimeError("the rollout ended without reaching the last bank tick")
        cap(cap.n_roll, None, None, states)                       # DEEPBANK tick 3 (j = t0 + 30): the state after the tick-2 plan was committed; the loop ends there, so the hook is called once more by hand''')
rep('''def run_windows(wins, *, planner_factory, store, tracks, J, ds_log, ds_own, proxy, hmax, batch=32, device="cpu", replay_chunks=(), tick0_check=True, state_cls=None, log=None, kb5=None):''',
    '''def run_windows(wins, *, planner_factory, store, tracks, J, ds_log, ds_own, proxy, hmax, batch=32, device="cpu", replay_chunks=(), tick0_check=True, state_cls=None, log=None, kb5=None, ticks=None):''')
rep('''tick0_check=tick0_check, state_cls=state_cls)
    for c in range(n_chunks):''', '''tick0_check=tick0_check, state_cls=state_cls, ticks=ticks)
    for c in range(n_chunks):''')
rep('''def check_readable_rows(cfg):''', '''def parse_ticks(text) -> tuple:
    """DEEPBANK ``--ticks``: the ticks of the m = 10 rollout kept as own states. Default ``1,2`` = ``G.TICKS`` = today's bank. A tick is 1..H // m (3): tick 3 (j = t0 + 30) is the state after the last commit."""
    try:
        t = tuple(sorted({int(x) for x in str(text).split(",") if x.strip() != ""}))
    except ValueError:
        raise SystemExit(f"REFUSED: --ticks {text!r} is not a comma-separated list of integers")
    top = H // G.REPLAN_STEPS
    if not t or any(x < 1 or x > top for x in t):
        raise SystemExit(f"REFUSED: --ticks {text!r}: every tick must be in 1..{top} (tick 0 is the logged state, never an own state; the rollout has {top} ticks)")
    return t


def check_readable_rows(cfg, ticks=None):''')
rep('''    j_min = D.effective_window_start(cfg.hist, cfg.window_start) + G.REPLAN_STEPS * min(G.TICKS)''',
    '''    j_min = D.effective_window_start(cfg.hist, cfg.window_start) + G.REPLAN_STEPS * min(G.TICKS if ticks is None else ticks)''')
rep('''    gen = generator_record(a)
''', '''    gen = generator_record(a)
    ticks = parse_ticks(getattr(a, "ticks", "1,2"))
    ticks_rec = None if ticks == tuple(G.TICKS) else list(ticks)   # DEEPBANK: written ONLY for a non-default depth, so a default bank is byte-identical to today's
''')
rep('''    rows = check_readable_rows(cfg)
''', '''    rows = check_readable_rows(cfg, ticks)
''')
rep('''"est_records": 2 * len(wins_shard), "est_shard_bytes": 2 * len(wins_shard) *''', '''"est_records": len(ticks) * len(wins_shard), "est_shard_bytes": len(ticks) * len(wins_shard) *''')
rep('''"readable_rows": rows, "device": str(device), **({} if gen_rec is None else {"generator": gen_rec})}''',
    '''"readable_rows": rows, "device": str(device), **({} if gen_rec is None else {"generator": gen_rec}), **({} if ticks_rec is None else {"ticks": ticks_rec})}''')
rep('''hmax=cfg.hmax, batch=a.batch, device=device, replay_chunks=replay_chunks, log=log, kb5=kb5)''', '''hmax=cfg.hmax, batch=a.batch, device=device, replay_chunks=replay_chunks, log=log, kb5=kb5, ticks=ticks)''')
rep('''"rollout": G.ROLLOUT, **({} if gen_rec is None else {"generator": gen_rec}), "constants":''', '''"rollout": G.ROLLOUT, **({} if gen_rec is None else {"generator": gen_rec}), **({} if ticks_rec is None else {"ticks": ticks_rec}), "constants":''')
rep('''for t in G.TICKS}
    warnings = []''', '''for t in ticks}
    warnings = []''')
rep('''"kind": "shard", "created_unix": time.time(), "argv": sys.argv, "plan": plan, **({} if gen_rec is None else {"generator": gen_rec}), "inputs"''',
    '''"kind": "shard", "created_unix": time.time(), "argv": sys.argv, "plan": plan, **({} if gen_rec is None else {"generator": gen_rec}), **({} if ticks_rec is None else {"ticks": ticks_rec}), "inputs"''')
rep('''for t in map(str, G.TICKS)}''', '''for t in map(str, common.get("ticks", G.TICKS))}''')
rep('''**({"generator": common["generator"]} if "generator" in common else {}),
                   "warnings"''', '''**({"generator": common["generator"]} if "generator" in common else {}), **({"ticks": common["ticks"]} if "ticks" in common else {}),
                   "warnings"''')
rep('''    g.add_argument("--dry-run", action="store_true",''', '''    g.add_argument("--ticks", default="1,2", help="DEEPBANK: the ticks of the m = 10 rollout kept as own states (j = t0 + 10 x tick). 1,2 (default) = today's bank, byte for byte; 1,2,3 adds the 6.0 s state (j = t0 + 30), at the "
                                                  "cost of one more model forward per window. Recorded in the header (key `ticks`) only when not the default")
    g.add_argument("--dry-run", action="store_true",''')
open(p, "w", encoding="utf-8", newline="").write(s)
print("ok")
