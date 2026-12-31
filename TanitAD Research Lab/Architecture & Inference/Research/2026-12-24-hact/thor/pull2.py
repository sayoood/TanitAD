"""How hard does every loss term pull on the shared picture-to-map layers? Gradient length of weight x term, on a smoke's model."""
import sys, torch, glob
sys.path[:0] = ["/home/nvidia/hact/tree_dev/stack", "/home/nvidia/hact/tree_dev/stack/scripts"]; import hact2_train as TR
run, pack = sys.argv[1], sys.argv[2]; k = torch.load(glob.glob(run + "/*.pt")[0], map_location="cpu", weights_only=False); c = TR.FitConfig(**k["fit"]); m, _, _ = TR.build(c, "cuda"); m.load_state_dict(k["model"]); d = TR.Scenes(pack, (sys.argv + ["/home/nvidia/hact/work2/trial/cells.npy"])[3], "cuda", limit=256); C = m.cfg
W = {"sel": 1, "haz": C.w_haz, "prog": .1, "ref": C.w_ref, "goal_O": C.w_goal, "goal_T": C.w_goal, "goal_S": C.w_goal, "occ_now": C.w_occ, "occ_O": C.w_occ, "occ_T": C.w_occ, "see_O": C.w_jepa, "see_T": C.w_jepa, "see_S": C.w_jepa, "sig": C.w_sig, "idm": C.w_idm}
sh = [p for n, p in m.named_parameters() if n.startswith(("emb.", "fuse.", "enc."))]; tot = {}
for i in range(3):
    r = torch.arange(i * 32, i * 32 + 32, device="cuda"); b = d.batch(r, d.choose(r, 16, 32, torch.Generator(device="cuda").manual_seed(i)))
    with torch.autocast("cuda", torch.bfloat16): lo = m.loss(b)
    for t, w in W.items():
        if t in lo: g = torch.autograd.grad(w * lo[t], sh, retain_graph=True, allow_unused=True); tot[t] = tot.get(t, 0) + float(torch.sqrt(sum(x.float().pow(2).sum() for x in g if x is not None))) / 3
print("pull on the shared layers:", {t: round(v, 4) for t, v in sorted(tot.items(), key=lambda q: -q[1])}); print("mix", [round(float(x), 2) for x in torch.nn.functional.softplus(m.mix)])
