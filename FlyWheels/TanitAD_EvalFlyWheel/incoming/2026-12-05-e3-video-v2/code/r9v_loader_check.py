"""r9v_loader_check.py -- prove the refcv9 (E3) model is built EXACTLY as the eval loader builds it and loads the trained checkpoint with ZERO missing / unexpected keys.
python r9v_loader_check.py --ckpt model_ema.pt --config config.json [--out record.json]   (CPU; ~60 s; run in its own process: r8_repoint must configure the loader env BEFORE it is imported)
Builds through tanitad.eval.refcv7_loader.build_model (train() replayed block by block, strict=True) -- the SAME call the battery roll and dump_heads_r9.py make -- and reads its own
``record['state_dict']``; then recounts parameters against config.json['param_breakdown'] (the trainer's own census)."""
import argparse, json, os, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TREE = Path(os.environ.get("R9V_TREE", "C:/Users/Admin/e3video_work/work/tree"))
os.environ["R8_LAUNCH_TREE"] = str(TREE)
os.environ.setdefault("R8_EVAL_KIT", "E:/refcv6_eval_kit")
BATT = TREE / "FlyWheels/TanitAD_EvalFlyWheel/incoming/2026-10-15-refcv8-milestone-battery/code"
sys.path.insert(0, str(BATT))
import r8_repoint as RP  # noqa: E402
RP.REMAP_OVERRIDES = Path(os.environ.get("R9V_REMAP", str(HERE / "r9v_remap_devbox.json")))
RP.configure_env()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True); ap.add_argument("--config", required=True); ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    from tanitad.eval import refcv7_loader as L
    cfg_json = json.load(open(a.config, encoding="utf-8"))
    model, cfg, args, rec = L.build_model(cfg_json, a.ckpt, "cpu", strict=True)
    sd = rec["state_dict"]
    n_par = sum(p.numel() for p in model.parameters())
    pb = cfg_json.get("param_breakdown", {})
    out = {"strict": sd["strict"], "n_missing": len(sd["missing"]), "n_unexpected": len(sd["unexpected"]), "missing": sd["missing"][:20], "unexpected": sd["unexpected"][:20],
           "n_params_built": int(n_par), "n_params_config_total": pb.get("total"), "arm": args.arm, "ckpt": a.ckpt,
           "ok": bool(sd["strict"] and not sd["missing"] and not sd["unexpected"] and (pb.get("total") is None or int(pb["total"]) == int(n_par)))}
    if a.out:
        Path(a.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out))
    return 0 if out["ok"] else 3


if __name__ == "__main__":
    sys.exit(main())
