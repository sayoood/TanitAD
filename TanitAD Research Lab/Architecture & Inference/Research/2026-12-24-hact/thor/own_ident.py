"""The model at the landed commit and the edited one with the new option off: the same start, losses, gradients and scores, bit for bit; one kind of model per call (lab_ident.py N)."""
import importlib.util, sys, torch
Q = "/home/nvidia/hact/q/tree/stack"; sys.path[:0] = [Q, Q + "/tests", Q + "/scripts", "/home/nvidia/gate_fix_2224/pytest_pkgs"]
def load(n, p):
    s = importlib.util.spec_from_file_location(n, p); m = importlib.util.module_from_spec(s); sys.modules[n] = m; s.loader.exec_module(m); return m
A = load("tanitad.models.hact2_old", "/home/nvidia/hact/tree_8d02b48e6efa/stack/tanitad/models/hact2.py"); B = load("tanitad.models.hact2_new", Q + "/tanitad/models/hact2.py")
import test_hact2 as T, test_hact2p as P
torch.set_num_threads(1); bad = 0
KINDS = [dict(say="factors", w_sel=0.0, p_hum=0.0), dict(future="copy"), dict(mirror=0.5, turn=10.0, shift=2.0, drop=0.1), dict(say="factors", w_sel=0.0, p_hum=0.0, cams=0.5, w_far=0.05, w_man=0.05), dict(ahead="corners", w_gap=0.2, path="driven")]
for more in [KINDS[int(sys.argv[1])]]:
    r = []
    for M in (A, B):
        torch.manual_seed(0); m = M.HAct2(M.HAct2Config(d=64, dp=64, enc_depth=1, wm_depth=1, **more)); b = T.batch(4, 6)
        if "cams" in more: b = P.labelled(b); b["own"] = P.own_of(P.labelled(T.batch(3, seed=4)))
        torch.manual_seed(5); lo = m.loss(b); lo["total"].backward()
        r.append(({k: v.detach() for k, v in lo.items() if k != "out"}, {n: p.grad for n, p in m.named_parameters()}, lo["out"]["score"].detach()))
    a, c = r; same = a[0].keys() == c[0].keys() and all(torch.equal(a[0][k], c[0][k]) for k in a[0]) and a[1].keys() == c[1].keys() and all((a[1][k] is None and c[1][k] is None) or torch.equal(a[1][k], c[1][k]) for k in a[1]) and torch.equal(a[2], c[2])
    print("ZZIDENT", more, "same" if same else "DIFFERENT", len(a[0]), "terms", len(a[1]), "gradients"); bad += not same
