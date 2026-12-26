"""MM 2026-12-03 ~07:05Z: CPU MECHANISM CHECK of H-POISON on the tiny REAL REFe (level2/build/tests/tiny.py: the real class, tiny config, no checkpoint).
Same sequence as pos3d_poison.py, with torch.autocast('cpu', bfloat16) in place of cuda autocast (CPU autocast also lowers matmul to bf16):
  A fp32 fresh | clear | B bf16 autocast | C fp32 NOT cleared | clear | D fp32.
Mechanism shown iff C != A (the fp32 forward after a bf16 one differs) AND D == A bit-exact (clearing restores it) AND the cached frustum after B
differs from the one after A.  Baked rig (calib None) and a per-sample rig (calib from the tiny model's baked rig, perturbed) are both exercised.
It measures the MECHANISM only; the cuda magnitude on C1 is pos3d_poison.py's job."""
import json
import sys

sys.path.insert(0, "E:/Projects/TanitAD-artifacts/level2/build/tests")
import torch  # noqa: E402
from tiny import tiny_model  # noqa: E402
import l2_common as C  # noqa: E402


def caches(model):
    return {(n, k): v for n, m in model.named_modules() for k, v in vars(m).items() if "cache" in k.lower() and isinstance(v, dict)}


def clear(model):
    n = 0
    for d in caches(model).values():
        n += len(d); d.clear()
    return n


def frust(model):
    return {key: v.detach().float().clone() for (n, k), d in caches(model).items() if k == "_pos3d_cache" for key, v in d.items()}


def main():
    torch.manual_seed(0)
    model = tiny_model(0).eval()
    ncam = model.cfg.n_cameras
    img = torch.rand(2, ncam, 3, model.cfg.img_h, model.cfg.img_w)
    base = torch.tensor(model.baked_calib(ncam), dtype=torch.float64)
    cal = torch.stack([base, base * 1.001], 0)                                   # two distinct per-sample rigs
    out = {"tool": "pos3d_cpu_mech/1", "torch": torch.__version__, "evidence": "MEASURED (tiny real REFe, CPU)", "cases": {}}
    for case, c in (("baked_rig", None), ("per_sample_rig", cal)):
        clear(model)
        with torch.no_grad():
            A = C.trunk_visual_ctx(model, img, c).float()
            fA = frust(model)
            clear(model)
            with torch.autocast("cpu", dtype=torch.bfloat16):
                B = C.trunk_visual_ctx(model, img, c).float()
            fB = frust(model)
            Cc = C.trunk_visual_ctx(model, img, c).float()
            clear(model)
            D = C.trunk_visual_ctx(model, img, c).float()
        common = [k for k in fA if k in fB]
        r = {"A_vs_C_max_abs": float((A - Cc).abs().max()), "A_eq_C": bool(torch.equal(A, Cc)), "A_eq_D": bool(torch.equal(A, D)),
             "frustum_keys_A": len(fA), "frustum_keys_B": len(fB), "frustum_same_keys": len(common),
             "frustum_B_vs_A_max_abs_normalised": max(float((fA[k] - fB[k]).abs().max()) for k in common) if common else None,
             "B_vs_A_max_abs": float((A - B).abs().max())}
        r["mechanism_shown"] = bool((not r["A_eq_C"]) and r["A_eq_D"] and (r["frustum_B_vs_A_max_abs_normalised"] or 0) > 0)
        out["cases"][case] = r
        print(case, json.dumps(r), flush=True)
    json.dump(out, open("E:/Projects/TanitAD-artifacts/level2/diag_route/POS3D_CPU_MECH.json", "w"), indent=1)


if __name__ == "__main__":
    main()
