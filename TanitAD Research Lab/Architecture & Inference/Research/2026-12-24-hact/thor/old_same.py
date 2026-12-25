"""Do the arms that exist already build the same weights and give the same loss, bit for bit, in the new code? CPU. old_same.py TREE -> prints a fingerprint."""
import hashlib, sys
sys.path[:0] = [sys.argv[1] + "/stack", sys.argv[1] + "/stack/scripts", sys.argv[1] + "/stack/tests"]
import torch
torch.set_num_threads(2)
import test_hact2 as T
for k in (dict(), dict(say="factors", w_sel=0.0, p_hum=0.0), dict(say="factors", future="copy")):
    m = T.model(**k); torch.manual_seed(5); lo = m.loss(T.batch()); lo["total"].backward()
    h = hashlib.sha256()
    for n, p in sorted(m.named_parameters()): h.update(n.encode()); h.update(p.detach().numpy().tobytes()); h.update(p.grad.numpy().tobytes() if p.grad is not None else b"-")
    print(k, h.hexdigest()[:16], float(lo["total"]))
