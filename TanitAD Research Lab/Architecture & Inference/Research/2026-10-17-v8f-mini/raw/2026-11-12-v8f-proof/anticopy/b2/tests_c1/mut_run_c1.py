"""Run the trainer of TREE with ONE deliberate mutation applied in memory (files on disk untouched). usage: mut_run_c1.py TREE m1|m2|m3|m4 -- trainer args
ADD177 section 4 R4: m1 context=1 -> None; m2 make_config applies 0; m3 .detach() on the re-rolled pred; m4 the re-roll branch deleted."""
import sys, types
tree, mut, args = sys.argv[1], sys.argv[2], sys.argv[3:]
TR = tree + "/stack/scripts/v8f_mini_train.py"
MD = tree + "/stack/tanitad/models/v8f_mini.py"
PAT = {
 "m1": (MD, 'False, context=1)["pred"]', 'False, context=None)["pred"]'),
 "m2": (TR, 'wm_aux_ctx=a.wm_aux_ctx,', 'wm_aux_ctx=0,'),
 "m3": (MD, 'False, context=1)["pred"]\n', 'False, context=1)["pred"].detach()\n'),
 "m4": (MD, 'if self.aux_ctx == 1:', 'if False:'),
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
