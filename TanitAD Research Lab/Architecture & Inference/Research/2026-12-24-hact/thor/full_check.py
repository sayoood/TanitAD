"""check_free of the launch gate on the FINISHED label files of all 82,977 scenes, on the processor. arg: 'plain' or the name of a planted fault."""
import sys, time
T = "/home/nvidia/hact/tree_8f1e751356fe/stack"; sys.path[:0] = [T + "/scripts", T]
import hact2_gate as G
W = "/home/nvidia/hact/work2"; f, p, k, t = f"{W}/free/free_0.npz,{W}/free/free_1.npz", f"{W}/pack2_train.npz,{W}/pack2_x.npz", sys.argv[1], time.time()
if k == "names": print("\n".join(G.FREE_FAULTS)); sys.exit()
r = G.check_free(f, p, G.relabeller()) if k == "plain" else G.check_free(f, p, G.relabeller(), change=G.FREE_FAULTS[k], n=6)
print("ZZFULL", k, "->", ("reasons to refuse: %s" % (r,)) if k == "plain" else ("caught" if r else "MISSED"), "%.0f s" % (time.time() - t), flush=True)
