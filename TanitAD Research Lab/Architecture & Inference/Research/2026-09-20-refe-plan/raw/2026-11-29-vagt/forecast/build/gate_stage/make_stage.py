"""B-F3 (PREREG_VAGT_FORECAST.md sec 6, 13): regenerates gate_stage/vagt_gate.py from the LIVE vagt/build/vagt_gate.py (read-only) by exact, asserted string edits, then writes
gate_stage/vagt_gate_forecast.patch (unified diff, `a/vagt_gate.py` -> `b/vagt_gate.py`; apply inside the landed refe dir:  patch -p1 < vagt_gate_forecast.patch).
Nothing here touches the live file.   python make_stage.py"""
import difflib
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
LIVE = HERE.parents[2] / "build" / "vagt_gate.py"
OUT = HERE / "vagt_gate.py"
s = LIVE.read_text(encoding="utf-8")
orig = s
n_edits = 0


def sub(old, new, count=1):
    global s, n_edits
    assert s.count(old) == count, f"expected {count} occurrence(s), found {s.count(old)}: {old[:90]!r}"
    s = s.replace(old, new)
    n_edits += 1


# ---- header
sub('''Checks G-HYG, G-DVB, G-LIVE, G-EVAL, G-CKPT, G-SUITE (G-CLOCK NA: labels are read from a store bound by its data-manifest listing; there is no label clock).''',
    '''B-F3 (PREREG_VAGT_FORECAST.md, FROZEN sha256 12f583f7..., ERRATUM_1 f3b563ec...): three more profiles, routed to the FORECAST trainer forecast_train.py (history head).  Their names and levers
(ARMS_HF maps each to (--vagt-fut-steps, --vagt-seed, --vagt-label-derange, --vagt-hist-frames, --vagt-hist-mode, --vagt-hist-ego)):
  refe_vagt_hf8       (8, 0, 0, 3, true,   1)  HF-s0, the primary
  refe_vagt_hf8_s1    (8, 1, 0, 3, true,   1)  HF-s1, the head-seed replicate (H-ESTIM-SEED-1)
  refe_vagt_hf8_rep   (8, 0, 0, 3, repeat, 1)  HF-REP, the attribution arm: t0's image in all three slots
  Every argv names the five history flags; --vagt-hist-keys is a DATA flag (its sha256 is bound into the token) and --vagt-hist-keys-sha256 is pinned to HF_KEYS_SHA256.  The four VAGT arms above
  are byte-for-byte unchanged (their profile dicts, so their fingerprints, do not move).  MINTABLE_HF is EMPTY until the PI GPU go (card sec 9: PENDING-GO); flipping it is the MM's edit.
  G-DVB (new): hist_frames / hist_mode / hist_ego / hist_keys_sha256 argv == built; the built key count == the registered 15,571; the pinned list is the sampler's index; the built head parameter
  count (2,398,757 at ctx 256) and the added history parameters (e_time, W_ego); the preflight resolved every key READY; the schedule is the EPOCH CAP (floor(keys/batch) x epochs / accum).
  Deliberate-regression arms (each must make G-DVB FAIL): fcst_dvb_hist_frames_drift | fcst_dvb_hist_mode_drift | fcst_dvb_hist_ego_drift | fcst_dvb_hist_keys_ignored | fcst_dvb_hist_keys_sha_unbound;
  G-LIVE: fcst_live_ego_term_dropped (W_ego built, its term dropped from the keys: its gradient is exactly 0).
Checks G-HYG, G-DVB, G-LIVE, G-EVAL, G-CKPT, G-SUITE (G-CLOCK NA: labels are read from a store bound by its data-manifest listing; there is no label clock).''')

# ---- constants and the DVB table
sub('''SUITE = [{"raw": [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", str(HERE / "tests" / "test_agent_head.py")], "token": " passed"}]''',
    '''SUITE = [{"raw": [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", str(HERE / "tests" / "test_agent_head.py")], "token": " passed"}]
# ---- B-F3: the forecast (history) arms
HF_KEYS_SHA256 = "91903bac9ab48c0c8095ae0e8f236f798bf035ad362b092daf3bc1395f80c1f9"      # HF_POOL_KEYS.txt (MEASURED, forecast/build/HF_POOL_KEYS.sha256; ERRATUM_1 sec 1)
HF_POOL_KEYS = 15571                                  # its key count over 237 logs
HF_CTX_DIM = 256                                      # the head's ctx width (REGISTERED --vagt-ctx-dim)
ARMS_HF = {"refe_vagt_hf8": (8, 0, 0, 3, "true", 1), "refe_vagt_hf8_s1": (8, 1, 0, 3, "true", 1), "refe_vagt_hf8_rep": (8, 0, 0, 3, "repeat", 1)}   # name -> (fut, seed, derange, hist_frames, hist_mode, hist_ego)
MINTABLE_HF = ()                                      # card sec 9 PENDING-GO (PI GPU go for three head trainings).  The MM sets ("refe_vagt_hf8", "refe_vagt_hf8_s1", "refe_vagt_hf8_rep") when the go is given.
HF_DATA_FLAGS = DATA_FLAGS + ("--vagt-hist-keys",)
HF_CARD = ("vagt/forecast/PREREG_VAGT_FORECAST.md sha256 12f583f7f1726a490e579a3171f5b55efb306274335bb7a1612d4125eb61aecc (FROZEN 2026-12-01) + ERRATUM_1_FORECAST.md "
           "sha256 f3b563ecfc4a870682cc9ceb042176dc1348084f25ca161b8ec885c383279a6f")
TEST_ENV: dict = {}                                   # tests only: extra env for the trainer subprocess (e.g. FCST_TEST_HIST).  EMPTY in a real gate; never read from os.environ.


def hist_head_params(fut: int, frames: int, ego: int, ctx_dim: int = HF_CTX_DIM) -> int:
    """the registered head parameter count of a history head: the parent's + e_time [frames, ctx] + (W_ego Linear(3 -> ctx): 3*ctx + ctx)."""
    return HEAD_PARAMS[fut] + frames * ctx_dim + ((3 * ctx_dim + ctx_dim) if ego else 0)


SUITE_HF = SUITE + [{"raw": [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", str(HERE / "tests" / t)], "token": " passed"}
                    for t in ("test_forecast_head.py", "test_forecast_train.py", "test_zg_forecast.py")]''')
sub('''"vagt_smoke_pool": "control", "vagt_smoke_synth_frames": "control", "vagt_build_only": "control"}''',
    '''"vagt_smoke_pool": "control", "vagt_smoke_synth_frames": "control", "vagt_build_only": "control",
       # B-F3: the five history levers.  Each is judged against the BUILT value (a regression arm per flag, fcst_dvb_*); the key list is a data flag bound by its sha256
       "vagt_hist_frames": "built", "vagt_hist_mode": "built", "vagt_hist_ego": "built", "vagt_hist_keys": "data", "vagt_hist_keys_sha256": "built"}''')

# ---- profiles()
sub('''             pool_keys: int = POOL_KEYS, frame_index_sha256: str = FRAME_INDEX_SHA256, suite=None, smoke_extra=()) -> dict:''',
    '''             pool_keys: int = POOL_KEYS, frame_index_sha256: str = FRAME_INDEX_SHA256, suite=None, smoke_extra=(), hf_keys_sha256: str = HF_KEYS_SHA256, hf_pool_keys: int = HF_POOL_KEYS) -> dict:''')
sub('''                     "frame_index_sha256": frame_index_sha256, "pool_keys": pool_keys, "head_params": HEAD_PARAMS[fut], "smoke_steps": SMOKE_STEPS, "smoke_extra": list(smoke_extra), "card": CARD}
    return out''',
    '''                     "frame_index_sha256": frame_index_sha256, "pool_keys": pool_keys, "head_params": HEAD_PARAMS[fut], "smoke_steps": SMOKE_STEPS, "smoke_extra": list(smoke_extra), "card": CARD}
    for name, (fut, seed, derange, hf, hmode, hego) in ARMS_HF.items():          # B-F3: NEW dicts only; the loop above is untouched
        req = {**{f: None for f in HF_DATA_FLAGS + OUTPUT_FLAGS + ("--vagt-frames",)}, **REGISTERED, "--vagt-ckpt-sha256": ckpt_sha256, "--vagt-exclude-sha256": exclude_sha256,
               "--vagt-include-sha256": include_sha256, "--vagt-frame-index-sha256": frame_index_sha256, "--vagt-fut-steps": str(fut), "--vagt-w-fut": "0.1", "--vagt-seed": str(seed),
               "--vagt-label-derange": str(derange), "--vagt-hist-frames": str(hf), "--vagt-hist-mode": hmode, "--vagt-hist-ego": str(hego), "--vagt-hist-keys-sha256": hf_keys_sha256}
        out[name] = {"name": name, "runner": "vagt", "vagt_rules": True, "vagt_fut": fut, "vagt_seed": seed, "vagt_derange": derange, "trainer": "vagt/forecast/build/forecast_train.py",
                     "parser_module": "forecast_train", "trainer_src": "forecast_train.py", "config_cls": "ForecastTrainConfig", "vagt_hist": {"frames": hf, "mode": hmode, "ego": hego},
                     "namespace_funcs": ("build_config", "run"), "live_terms": LIVE_TERMS[fut], "data_flags": HF_DATA_FLAGS, "output_flags": OUTPUT_FLAGS, "forbidden_flags": CONTROL_FLAGS,
                     "required_flags": req, "suite": [dict(e) for e in (SUITE_HF if suite is None else suite)], "checks": CHECKS, "na_ok": ("G-CLOCK",),
                     "clock_na": "labels are read from a store bound by its data-manifest listing: there is no label clock", "mintable": name in MINTABLE_HF, "require_commit": True, "rehearsal": False,
                     "ckpt_sha256": ckpt_sha256, "exclude_sha256": exclude_sha256, "hc40_logs": hc40_logs, "include_sha256": include_sha256, "include_logs": include_logs,
                     "frame_index_sha256": frame_index_sha256, "pool_keys": hf_pool_keys, "head_params": hist_head_params(fut, hf, hego), "smoke_steps": SMOKE_STEPS, "smoke_extra": list(smoke_extra),
                     "hf_keys_sha256": hf_keys_sha256, "card": HF_CARD}
    return out''')

# ---- routing
sub('''def profile_name_for_argv(argv: list) -> str:
    import gate_token as GT
    f, sd, dr = (GT.flag_values(argv, k) for k in ("--vagt-fut-steps", "--vagt-seed", "--vagt-label-derange"))''',
    '''def profile_name_for_argv(argv: list) -> str:
    import gate_token as GT
    hf = GT.flag_values(argv, "--vagt-hist-frames")
    if hf:                                                       # B-F3: an argv that names the history levers routes among the forecast arms only
        f, sd, dr, hm, he = (GT.flag_values(argv, k) for k in ("--vagt-fut-steps", "--vagt-seed", "--vagt-label-derange", "--vagt-hist-mode", "--vagt-hist-ego"))
        try:
            key = (int(f[0]), int(sd[0]), int(dr[0]), int(hf[0]), str(hm[0]), int(he[0]))
        except (IndexError, ValueError):
            raise SystemExit(f"REFUSED: the argv names no complete (fut-steps, seed, label-derange, hist-frames, hist-mode, hist-ego) = ({f}, {sd}, {dr}, {hf}, {hm}, {he})")
        for name, k in ARMS_HF.items():
            if k == key:
                return name
        raise SystemExit(f"REFUSED: the argv is no registered VAGT forecast arm ((fut-steps, seed, label-derange, hist-frames, hist-mode, hist-ego) = {key}; registered {sorted(ARMS_HF.values())})")
    f, sd, dr = (GT.flag_values(argv, k) for k in ("--vagt-fut-steps", "--vagt-seed", "--vagt-label-derange"))''')

# ---- refusals: the key list must be named
sub('''    o = GT.flag_values(argv, "--vagt-out")
    if o and Path(o[0]).is_dir() and any(Path(o[0]).iterdir()):''',
    '''    if prof.get("vagt_hist"):
        hk = GT.flag_values(argv, "--vagt-hist-keys")
        if hk and not str(hk[0]).strip():
            out.append(f"{name}: --vagt-hist-keys is empty: the forecast arms train on the pinned HF_POOL_KEYS.txt")
    o = GT.flag_values(argv, "--vagt-out")
    if o and Path(o[0]).is_dir() and any(Path(o[0]).iterdir()):''')

# ---- trainer env / path
sub('''    env.update(extra or {})
    return env''', '''    env.update(TEST_ENV)
    env.update(extra or {})
    return env''')
sub('''def _run_trainer(argv: list, arm, env_extra=None) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(HERE / "vagt_train.py"), *argv], cwd=str(HERE), env=_trainer_env(arm, env_extra), capture_output=True, text=True, encoding="utf-8", errors="replace")''',
    '''def _trainer_path(prof: dict) -> Path:
    """the trainer script of a profile: next to this file when landed (refe/vagt_train.py, refe/forecast_train.py), else the module file the profile's parser module was imported from."""
    src = prof.get("trainer_src", "vagt_train.py")
    p = HERE / src
    if p.is_file():
        return p
    return Path(importlib.import_module(prof.get("parser_module", "vagt_train")).__file__)


def _run_trainer(argv: list, arm, env_extra=None, trainer=None) -> subprocess.CompletedProcess:
    script = Path(trainer) if trainer else HERE / "vagt_train.py"
    return subprocess.run([sys.executable, str(script), *argv], cwd=str(script.parent), env=_trainer_env(arm, env_extra), capture_output=True, text=True, encoding="utf-8", errors="replace")''')

# ---- G-HYG
sub('''    cls = T.VagtTrainConfig
    if C.arm_is("vagt_hyg_cfg_guard_removed", arm):
        cls = dataclasses.make_dataclass("VagtTrainConfigUnguarded", [(f.name, f.type) for f in dataclasses.fields(T.VagtTrainConfig)])''',
    '''    CFG = getattr(T, prof.get("config_cls", "VagtTrainConfig"))
    cls = CFG
    if C.arm_is("vagt_hyg_cfg_guard_removed", arm):
        cls = dataclasses.make_dataclass("VagtTrainConfigUnguarded", [(f.name, f.type) for f in dataclasses.fields(CFG)])''')
sub('''    src = (HERE / prof["trainer_src"]).read_text(encoding="utf-8")''', '''    src = _trainer_path(prof).read_text(encoding="utf-8")''')
sub('''    fields = {"vagt_" + f.name for f in dataclasses.fields(T.VagtTrainConfig)}''', '''    fields = {"vagt_" + f.name for f in dataclasses.fields(CFG)}''')

# ---- G-DVB
sub('''    r = _run_trainer(_derived(argv, work / "build", ["--vagt-build-only"] + prof.get("smoke_extra", [])), arm)
    det["build_rc"] = r.returncode''', '''    r = _run_trainer(_derived(argv, work / "build", ["--vagt-build-only"] + prof.get("smoke_extra", [])), arm, trainer=_trainer_path(prof))
    det["build_rc"] = r.returncode''')
sub('''            "ckpt_sha256": ns.vagt_ckpt_sha256, "exclude_sha256": ns.vagt_exclude_sha256, "include_sha256": ns.vagt_include_sha256}
    for k, v in want.items():''', '''            "ckpt_sha256": ns.vagt_ckpt_sha256, "exclude_sha256": ns.vagt_exclude_sha256, "include_sha256": ns.vagt_include_sha256}
    hist = prof.get("vagt_hist")
    if hist:                                                       # B-F3: the history levers, argv == built (each has its fcst_dvb_* regression arm)
        want.update({"hist_frames": ns.vagt_hist_frames, "hist_mode": ns.vagt_hist_mode, "hist_ego": ns.vagt_hist_ego, "hist_keys_sha256": ns.vagt_hist_keys_sha256})
        det["hist_built"] = {k: b.get(k) for k in ("hist_frames", "hist_mode", "hist_ego", "hist_keys_sha256", "hist_keys_n", "e_time_built", "w_ego_built", "n_hist_params", "n_slots", "slot_offsets_s")}
    for k, v in want.items():''')
sub('''    pool = au["pool_keys"]
    if pool != prof["pool_keys"]:''', '''    if hist:
        if (ns.vagt_hist_frames, ns.vagt_hist_mode, ns.vagt_hist_ego) != (hist["frames"], hist["mode"], hist["ego"]) or ns.vagt_hist_keys_sha256 != prof["hf_keys_sha256"] or b.get("hist_keys_sha256") != prof["hf_keys_sha256"]:
            reasons.append(f"G-DVB history: argv ({ns.vagt_hist_frames}, {ns.vagt_hist_mode}, {ns.vagt_hist_ego}) keys {ns.vagt_hist_keys_sha256[:12]} / built keys {str(b.get('hist_keys_sha256'))[:12]} is not the registered "
                           f"({hist['frames']}, {hist['mode']}, {hist['ego']}) keys {prof['hf_keys_sha256'][:12]}")
        if b.get("hist_keys_n") != prof["pool_keys"]:
            reasons.append(f"G-DVB history keys: the sampler's index holds {b.get('hist_keys_n')} keys, the registered pinned list {prof['pool_keys']}: the list is not what the head trains on")
        exp_hp = (hist["frames"] * ns.vagt_ctx_dim) + ((hist["frames"] * ns.vagt_ctx_dim + ns.vagt_ctx_dim) if hist["ego"] else 0)
        if b.get("n_hist_params") != exp_hp or b.get("e_time_built") is not True or b.get("w_ego_built") is not bool(hist["ego"]) or b.get("n_slots") != hist["frames"]:
            reasons.append(f"G-DVB history head: built e_time {b.get('e_time_built')} W_ego {b.get('w_ego_built')} adding {b.get('n_hist_params')} parameters over {b.get('n_slots')} slots; the argv implies {exp_hp} (W_ego {bool(hist['ego'])}) over {hist['frames']}")
        pf = au.get("hist_preflight") or {}
        if pf.get("keys") != prof["pool_keys"] or pf.get("not_ready") != 0 or pf.get("ctrl_failed") != 0:
            reasons.append(f"G-DVB history preflight: {pf}: every training key must resolve READY and pass CTRL-FRAME (and CTRL-REP-ID in repeat mode) before any GPU time is spent")
        if au.get("hist_keys_outside_pool") != 0:
            reasons.append(f"G-DVB history keys: {au.get('hist_keys_outside_pool')} keys outside the training pool")
    pool = au["pool_keys"]
    if pool != prof["pool_keys"]:''')
sub('''    exp_total = min(ns.vagt_max_updates, int(math.ceil(pool / ns.vagt_batch * ns.vagt_epochs / ns.vagt_accum)))''',
    '''    exp_total = min(ns.vagt_max_updates, int(math.ceil(pool / ns.vagt_batch * ns.vagt_epochs / ns.vagt_accum)))
    if hist:                                                       # B-F3: the card's epoch cap binds below max-updates (sec 3); the schedule is the floor form (no partial third epoch)
        exp_total = min(ns.vagt_max_updates, (pool // ns.vagt_batch) * ns.vagt_epochs // ns.vagt_accum)
        det["schedule"] = {"steps_per_epoch": pool // ns.vagt_batch, "epoch_cap_updates": (pool // ns.vagt_batch) * ns.vagt_epochs // ns.vagt_accum, "total_updates": b.get("total_updates")}''')
sub('''    for f, k in (("--vagt-ckpt", "ckpt_sha256"), ("--vagt-exclude-logs", "exclude_sha256"), ("--vagt-include-logs", "include_sha256"), ("--vagt-frame-index", None)):''',
    '''    for f, k in (("--vagt-ckpt", "ckpt_sha256"), ("--vagt-exclude-logs", "exclude_sha256"), ("--vagt-include-logs", "include_sha256"), ("--vagt-frame-index", None), *((("--vagt-hist-keys", "hist_keys_sha256"),) if hist else ())):''')
sub('''        reasons.append(f"G-DVB {f}: the data manifest sha256 {str((data.get(f) or {}).get('sha256'))[:16]} != the trainer's read")
    return C.verdict("G-DVB", reasons, det, arm=arm, rehearsal=rehearsal, inputs_read={f: data[f] for f in DATA_FLAGS if f in data})''',
    '''        reasons.append(f"G-DVB {f}: the data manifest sha256 {str((data.get(f) or {}).get('sha256'))[:16]} != the trainer's read")
    return C.verdict("G-DVB", reasons, det, arm=arm, rehearsal=rehearsal, inputs_read={f: data[f] for f in (prof.get("data_flags") or DATA_FLAGS) if f in data})''')

# ---- G-LIVE
sub('''    ldd, ldn = done.get("label_derange") or {}, int(GT_flag(argv, "--vagt-label-derange"))
    det["label_derange"] = ldd''', '''    if prof.get("vagt_hist"):                                      # B-F3: e_time and W_ego each receive a finite non-zero gradient; the weight-0 control reads exactly 0.0
        if not (L.get("e_time_grad_abs") or 0.0) > 0.0:
            reasons.append(f"live probe: e_time received NO gradient (|g| {L.get('e_time_grad_abs')})")
        if prof["vagt_hist"]["ego"] and not (L.get("w_ego_grad_abs") or 0.0) > 0.0:
            reasons.append(f"live probe: W_ego received NO gradient (|g| {L.get('w_ego_grad_abs')}): the ego term does not reach the keys")
        if Z.get("e_time_grad_abs") != 0.0 or (prof["vagt_hist"]["ego"] and Z.get("w_ego_grad_abs") != 0.0):
            reasons.append(f"weight-0 control: e_time |g| {Z.get('e_time_grad_abs')} / W_ego |g| {Z.get('w_ego_grad_abs')} (must be EXACTLY 0.0)")
    ldd, ldn = done.get("label_derange") or {}, int(GT_flag(argv, "--vagt-label-derange"))
    det["label_derange"] = ldd''')
sub('''    return C.verdict("G-LIVE", reasons, det, arm=arm, rehearsal=rehearsal, inputs_read={f: data[f] for f in DATA_FLAGS if f in data})


def _load_head(ck):
    import agent_head as AH
    h = AH.build_head(AH.VagtConfig(**ck["meta"]["head_config"]))
    h.load_state_dict(ck["head"])
    return h.eval()''', '''    return C.verdict("G-LIVE", reasons, det, arm=arm, rehearsal=rehearsal, inputs_read={f: data[f] for f in (prof.get("data_flags") or DATA_FLAGS) if f in data})


FORECAST_FORMAT = "vagt_forecast_head/1"


def _load_head(ck):
    if ck.get("format") == FORECAST_FORMAT:                        # B-F3: a history head; forecast_head is imported only for it
        import forecast_head as FH
        h = FH.build_forecast_head(FH.ForecastConfig(**ck["meta"]["head_config"]))
    else:
        import agent_head as AH
        h = AH.build_head(AH.VagtConfig(**ck["meta"]["head_config"]))
    h.load_state_dict(ck["head"])
    return h.eval()


def _head_apply(head, p):
    """the head's forward on a probe.npz: ctx_in (+ ego_in when the head was built with W_ego)."""
    import torch
    ctx = torch.from_numpy(p["ctx_in"])
    cfg = head.cfg
    if getattr(cfg, "hist_frames", 0):
        return head(ctx, torch.from_numpy(p["ego_in"]) if cfg.hist_ego else None)
    return head(ctx)''')

# ---- G-EVAL / G-CKPT
sub('''    if ck.get("format") != "vagt_head/1" or m.get("ckpt_sha256") != prof["ckpt_sha256"]''', '''    if ck.get("format") != (FORECAST_FORMAT if prof.get("vagt_hist") else "vagt_head/1") or m.get("ckpt_sha256") != prof["ckpt_sha256"]''')
sub('''    with torch.no_grad():
        o = head(torch.from_numpy(p["ctx_in"]))
    dd = max(''', '''    with torch.no_grad():
        o = _head_apply(head, p)
    dd = max(''')
sub('''        r = _run_trainer(_derived(argv, out, extra, drop=("--vagt-out", "--vagt-seed")) + ["--vagt-seed", str(sd)], arm)''',
    '''        r = _run_trainer(_derived(argv, out, extra, drop=("--vagt-out", "--vagt-seed")) + ["--vagt-seed", str(sd)], arm, trainer=_trainer_path(prof))''')
sub('''    with torch.no_grad():
        o = head(torch.from_numpy(p["ctx_in"]))
    if max(float(np.abs(v.numpy() - p[k]).max()) for k, v in o.items()) != 0.0:''', '''    with torch.no_grad():
        o = _head_apply(head, p)
    if max(float(np.abs(v.numpy() - p[k]).max()) for k, v in o.items()) != 0.0:''')
sub('''        r = _run_trainer(_derived(argv, smoke, ["--vagt-smoke-steps", str(SMOKE_STEPS), "--vagt-smoke-batch", SMOKE_BATCH] + prof.get("smoke_extra", [])), arm)''',
    '''        r = _run_trainer(_derived(argv, smoke, ["--vagt-smoke-steps", str(SMOKE_STEPS), "--vagt-smoke-batch", SMOKE_BATCH] + prof.get("smoke_extra", [])), arm, trainer=_trainer_path(prof))''')

assert s != orig
OUT.write_text(s, encoding="utf-8", newline="\n")
a = orig.splitlines(keepends=True)
b = s.splitlines(keepends=True)
patch = "".join(difflib.unified_diff(a, b, "a/vagt_gate.py", "b/vagt_gate.py", n=3))
(HERE / "vagt_gate_forecast.patch").write_text(patch, encoding="utf-8", newline="\n")
print(f"edits applied: {n_edits}; staged {OUT.name} ({len(b)} lines, live {len(a)}); patch {len(patch.splitlines())} lines")
