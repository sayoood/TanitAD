"""EXPLORATORY, post hoc, CPU. Diagnosis 12: what the safety estimates of the small heads are worth for the choice of plan, added to HAct V (R2, 3,000 scenes). Strength chosen on 30 training logs the heads never
fitted. Paired bootstrap over logs, B 2,000."""
src = open("/home/nvidia/hact/diag6_read.py").read(); a = src.index("b, ok = std(R2"); b_ = src.index("def gain("); c = src.index("print(\"choice of plan on R2")
head = src[:src.index("Q = {a:")]; exec(head); log = R2["log"]; exec(src[b_:c])
WS = (0, .1, .25, .5, 1, 2, 4); ls = lambda q: np.log(np.clip(1 - q, 1e-4, 1)).sum(-1); load = lambda a, s: np.load(f"{D}/pred_{a}_{s}.npz")
hv = [gain(R2, 0, 0, R2["H"][f"V{r}"][0]) for r in (0, 1)]; print("HAct V alone", boot(np.mean(hv, 0), log)); T = R2["terms"].astype(np.float64)
true = lambda P: np.log(np.clip((P["terms"][..., [0, 1, 2]] >= .999).astype(float), 1e-4, 1)).sum(-1)
print("ceiling: true safety added to V", boot(np.mean([gain(R2, true(R2), 4, R2["H"][f"V{r}"][0]) for r in (0, 1)], 0) - np.mean(hv, 0), log))
def one(name, f):
    d, ws = [], []
    for r in (0, 1):
        ev, er = f(r, "val"), f(r, "r2"); v = [gain(VA, ev, w, VA["H"][f"V{r}"][0]).mean() for w in WS]; w = WS[int(np.argmax(v))]; ws.append(w); d.append(gain(R2, er, w, R2["H"][f"V{r}"][0]) - hv[r])
    print(f"{name:58s} minus V: {boot(np.mean(d, 0), log)}  strengths {ws}")
for nm, fmt in (("head on V's state and V's plan code", "code_V{r}"), ("same, HAct's draw of plans", "hs_code_V{r}"), ("head on V's state, plan positions", "state_V{r}"), ("pooled reader, encoder features 8 x 20", "pool8x20"), ("path reader, 26 x 64", "c26x64")):
    one(nm, lambda r, k, fmt=fmt: np.mean([ls(load(fmt.format(r=r), s)[k]) for s in (0, 1)], 0))
one("path reader 26 x 64 and head on V's state together", lambda r, k: np.mean([ls(load(n.format(r=r), s)[k]) for s in (0, 1) for n in ("c26x64", "code_V{r}")], 0))
print("ZZDIAG12_DONE")
