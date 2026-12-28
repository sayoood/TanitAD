"""training python, processor. The echo of card H-HACT2-22 (ego_copy.py fit, same seed and data, copied), checked against p/ego/echo.npz on D, then asked about the simulated scenes."""
import time
import numpy as np, torch
from y_com import *
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", 6)))
TT = np.array([0.5, 1, 1.5, 2, 3, 4, 5, 6]); KN = [0, 1, 2, 3, 5, 7, 9, 11]


def ego_in(z):
    v, a, r = (z[k].astype(np.float32) for k in ("v0", "a0", "yr")); return np.column_stack([v / 10, a / 3, r / 0.3, np.eye(4, dtype=np.float32)[z["cmd"].astype(int)]])


def carry_on(z):
    return np.stack([z["v0"].astype(float)[:, None] * TT, np.zeros((len(z["v0"]), 8))], -1)


t0 = time.time(); X, Y_, M, B = [], [], [], []; W2 = H + "work2/"
for s in ("train", "x"):
    z = np.load(W2 + f"pack2_{s}.npz"); z = {k: z[k] for k in ("v0", "a0", "yr", "cmd", "log_xy", "log_ok")}; X.append(ego_in(z)); B.append(carry_on(z)); Y_.append(z["log_xy"][:, KN]); M.append(z["log_ok"][:, KN])
X, B, T_, M = torch.tensor(np.concatenate(X)), torch.tensor(np.concatenate(B), dtype=torch.float32), torch.tensor(np.nan_to_num(np.concatenate(Y_)), dtype=torch.float32), torch.tensor(np.concatenate(M), dtype=torch.float32)
torch.manual_seed(0); f = torch.nn.Sequential(torch.nn.Linear(7, 256), torch.nn.GELU(), torch.nn.Linear(256, 256), torch.nn.GELU(), torch.nn.Linear(256, 256), torch.nn.GELU(), torch.nn.Linear(256, 16)); E, n = 30, len(X); st = E * (n // 1024)
op = torch.optim.AdamW(f.parameters(), 2e-3, weight_decay=1e-4); sh = torch.optim.lr_scheduler.OneCycleLR(op, 2e-3, total_steps=st)
for e in range(E):
    p = torch.randperm(n)
    for i in range(n // 1024):
        j = p[i * 1024:(i + 1) * 1024]; d = (f(X[j]).view(-1, 8, 2) * 10 + B[j] - T_[j]).norm(dim=-1); lo = (d * M[j]).sum() / M[j].sum(); op.zero_grad(); lo.backward(); op.step(); sh.step()


def ask(q):
    with torch.no_grad():
        return (f(torch.tensor(ego_in(q))).view(-1, 8, 2) * 10).numpy() + carry_on(q)


P = np.load(W2 + "pack2_d.npz"); q = {k: P[k] for k in ("v0", "a0", "yr", "cmd", "token")}; old = np.load(H + "p/ego/echo.npz"); assert np.array_equal(old["token"], q["token"])
dif = float(np.abs(ask(q) - old["echo"]).max()); print("ZZY_ECHOCTL largest difference from p/ego/echo.npz on D: %.4f m over %d scenes (scenes fitted on: %d, last loss %.3f)" % (dif, len(q["token"]), n, float(lo)))
assert dif < 0.05, "the echo does not repeat"
z = np.load(W + "in.npz"); y = ask({k: z[k] for k in ("v0", "a0", "yr", "cmd")}).astype(np.float32)
np.savez(W + "plan_echo.npz", token=z["token"], plan=y, ctl=dif); torch.save(f.state_dict(), W + "echo.pt"); print("ZZY_ECHO done", len(y), round(time.time() - t0), "s")
