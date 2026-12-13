"""roll N real sample clips of one checkpoint under one code tree (CPU); plans only, never a reading. argv: tree ckpt config batt out n"""
import os, sys, types, time
T, CK, CFG, BATT, OUT, N = sys.argv[1:7]
os.environ.update(TANITAD_REPO=T, R8_LAUNCH_TREE=T, R8_EVAL_KIT="C:/Users/Admin/l6smoke/kit", R8_BATTERY_CODE=BATT, CUDA_VISIBLE_DEVICES="-1", TANITAD_R10_EVAL_RANK=os.environ.get("TANITAD_R10_EVAL_RANK", ""))
if not os.environ["TANITAD_R10_EVAL_RANK"]: os.environ.pop("TANITAD_R10_EVAL_RANK")
W = "C:/Users/Admin/l7ns2_work"; INC = T + "/FlyWheels/TanitAD_EvalFlyWheel/incoming"
sys.path[:0] = [T + "/stack", T + "/taniteval", INC + "/2026-09-28-refcv7-standard-tests/navsim/code"]
import tanitad, numpy as np, torch
assert tanitad.__file__.replace("\\", "/").lower().startswith(T.lower() + "/stack/"), tanitad.__file__
v = types.ModuleType("tanitad.rl.ddv2_refcv10"); v.MOVES = []; v.DOSES = []
try:
    import tanitad.rl
except ModuleNotFoundError: sys.modules['tanitad.rl'] = types.ModuleType('tanitad.rl')
sys.modules["tanitad.rl.ddv2_refcv10"] = v; sys.modules["tanitad.rl"].ddv2_refcv10 = v
import importlib.util
s = importlib.util.spec_from_file_location("probe", "C:/Users/Admin/l6queue/out/stack/scripts/r10rl_probe.py"); P = importlib.util.module_from_spec(s); s.loader.exec_module(P)
a = types.SimpleNamespace(bridge_code=W + "/gpu/pkg/code", inputs=W + "/sample/inputs/navtrain_sample_inputs.json.gz", bank1=W + "/sample/frame_bank", bank1_kind="navtest", logs_root=W + "/sample/openscene/navsim_logs/trainval",
    road_plane=INC + "/2026-09-23-refcv6-standard-tests/navsim/raw/inputs/road_plane_navhard_warmup_logs.json", tokens_file="C:/Users/Admin/l6inputs/sample_tok.json", arm="R8_LEGAL", limit=int(N), device="cpu", precision="auto",
    ckpt=CK, config=CFG, exact_dedup=False, gpu_lock_token="")
src = P.BridgeSource(a); out = {}
for arm in ("R8_LEGAL", "R8_LEGAL_s1"):
    src.a.arm = arm; src.spec = src.B.ARMS8[arm]
    for tok in src.tokens:
        t = time.time(); rows, decl, nav, vmax, hist, g, vv, seed = src.scene(tok)
        r = src.B.run_model8(src.model, rows, decl, nav, vmax, hist, g, vv, src.steps, seed, "cpu", r8_nav=src.nav_row)
        out[f"{arm}|{tok}"] = r["traj_f32"]; print(arm, tok[:6], r["diag"]["sel_idx"], f"{time.time() - t:.1f}s", flush=True)
np.savez(OUT, **out); print("ZZROLL4_DONE", len(out))
