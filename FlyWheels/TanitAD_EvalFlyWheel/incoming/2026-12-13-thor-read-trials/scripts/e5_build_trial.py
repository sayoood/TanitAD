import sys, torch
W = "F:/TanitAD-scratch/bevtrial/e5/"; sys.path.insert(0, W + "tools/stack")
from tanitad.eval import refcv7_loader as L
import traceback
for arm, ck in (("nt-a1x-cont-s0", "C:/Users/Admin/l6smoke/ckpt_ema_21837.pt"), ("nt-a1-s0", "F:/TanitAD-scratch/bevtrial/xt/in/runs/nt-a1-s0/ckpt_ema_12478.pt")):
    try:
        c = L.load_config(W + "in/" + arm + "/config.json"); r = L.build_model(c, ck, "cpu"); m = r[0]
        print("ZZBUILD_OK", arm, type(m).__name__, getattr(m.core, "tac_decoder_v6", None) is not None or "tac?", flush=True); del r, m
    except BaseException as e:
        print("ZZBUILD_FAIL", arm, type(e).__name__, str(e)[:700].encode("ascii", "replace").decode(), flush=True)
