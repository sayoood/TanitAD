"""Run the trainer of TREE with ONE deliberate mutation applied in memory (files on disk untouched). usage: mut_run_d1.py TREE m1|m2|m3 -- trainer args
ADD178 section 3 D3: m1 the per-depth averaging removed (the reduction back to the flat mean); m2 make_config applies 0; m3 .detach() on the balanced term."""
import sys, types
tree, mut, args = sys.argv[1], sys.argv[2], sys.argv[3:]
TR = tree + "/stack/scripts/v8f_mini_train.py"
MD = tree + "/stack/tanitad/models/v8f_mini.py"
PAT = {
 "m1": (MD, "    return ((s / n.clamp_min(1.0)) * has).sum() / has.sum().clamp_min(1.0)\n", "    return (v * mf).sum() / mf.sum().clamp_min(1.0)\n"),
 "m2": (TR, "wm_aux_depth_bal=a.wm_aux_depth_bal,", "wm_aux_depth_bal=0,"),
 "m3": (MD, "    return ((s / n.clamp_min(1.0)) * has).sum() / has.sum().clamp_min(1.0)\n", "    return (((s / n.clamp_min(1.0)) * has).sum() / has.sum().clamp_min(1.0)).detach()\n"),
}
path, old, new = PAT[mut]
src = open(path, encoding="utf-8", newline="").read()
assert src.count(old) == 1, (mut, src.count(old))
src = src.replace(old, new)
sys.path[:0] = [tree + "/stack", tree + "/stack/scripts", tree]
if path == MD:
    import tanitad.models as pkg
    mod = types.ModuleType("tanitad.models.v8f_mini"); mod.__file__ = MD
    sys.modules["tanitad.models.v8f_mini"] = mod; setattr(pkg, "v8f_mini", mod)
    exec(compile(src, MD, "exec"), mod.__dict__)
    src = open(TR, encoding="utf-8", newline="").read()
sys.argv = [TR] + args
exec(compile(src, TR, "exec"), {"__name__": "__main__", "__file__": TR})
