"""bsm_asup.py -- the along_sup_probe of the B-s launch kit (CPU math on a COPY of the BUILT model; called by bsm_sc.py on the real argv's model, probe batch and DAgger swap, and by the kit's tests on the trainer's own fixtures).
`along_sup_probe(T, torch, model, batch, dag, w, windows, steps)` returns (probe, label_check):
  probe        on the first probe step that swaps rows: n_rows, n_swapped, n_ok_rows, the term (finite, logged under the loss terms' `along_sup` key), total(with) - total(without) (= w x term), the number of swapped rows
               with dv_tgt != 0, the gradient of the term ALONE on along_head.* (the copy's head woken so every layer is reachable; n_head_params_zero_grad must read 0), the controls the term cannot reach
               (prior.*, head_o.2.*: EXACTLY 0.0), and the all-false-mask control (term 0.0, head gradient EXACTLY 0.0).
  label_check  over `steps` swaps (p = 1.0): dv_tgt as the trainer computes it (``along_sup_labels``) against an independent recomputation = the LOGGED speed (kin3[:, 0] of the batch before the swap) minus the bank record's OWN
               speed read straight from the bank's arrays (bank.a['kin3'][record_idx, 0]); n rows, max abs difference, mean dv_tgt, median |dv_tgt|.
Nothing here trains: no optimizer step, no write; the model is deep-copied."""
import copy
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
LABEL_SOURCE = "bank arrays (bank.a['kin3'][record_idx, 0]) vs logged kin3[:, 0] of the probe batch"


def _gsum(named, prefix=None, names=None):
    tot = 0.0
    for n, p in named.items():
        if (prefix is not None and n.startswith(prefix)) or (names is not None and n in names):
            if p.grad is not None:
                tot += float(p.grad.abs().sum())
    return tot


def along_sup_probe(T, torch, model, batch, dag, w, windows, steps=20, step0=1_000_000):
    import numpy as np
    m = copy.deepcopy(model).cpu()
    m.train()
    bt = {k: (v.detach().cpu() if torch.is_tensor(v) else v) for k, v in batch.items()}
    g = torch.Generator().manual_seed(21)
    with torch.no_grad():                                                   # wake the copy's head: a zero last layer blocks the gradient of every layer under it
        for p_ in m.along_head.parameters():
            p_.copy_(torch.randn(p_.shape, generator=g) * 0.3)
    asup = T.AlongSup(float(w), str(windows)).attach(m)
    named = dict(m.named_parameters())
    head_names = [n for n in named if n.startswith("along_head.")]
    o2_names = [n for n in named if n.startswith("head_o.2.")]
    probe, ys, maxd, n_lab = None, [], 0.0, 0
    try:
        for i in range(int(steps)):
            v_log = bt["kin3"][:, 0].float().clone()
            b2 = dag.apply(bt, step0 + i, p=1.0)
            sel = dag.last["sel"].cpu().bool()
            rows = sel.nonzero(as_tuple=True)[0]
            if rows.numel() == 0:
                continue
            idx = np.asarray(dag.last["record_idx"]).astype(np.int64)
            y, ok = T.along_sup_labels(v_log, b2, windows, sel)
            own64 = np.asarray(dag.bank.a["kin3"])[idx, 0].astype(np.float64)
            exp = v_log[rows].double().numpy() - own64
            act = y[rows].double().numpy()
            fin = np.isfinite(exp)
            if fin.any():
                maxd = max(maxd, float(np.abs(exp[fin] - act[fin]).max()))
                n_lab += int(fin.sum())
                ys.append(act[fin])
            if probe is None:
                asup.clear()
                m.zero_grad(set_to_none=True)
                Tt = m.loss(b2, p_gt=0.5, gen=torch.Generator().manual_seed(7))["terms"]
                dv_hat = asup.cap[0]
                term_g = T.along_sup_term(dv_hat, y, ok)
                T2 = asup.add(Tt, y, ok)
                term = float(T2["along_sup"])
                probe = {"n_rows": int(sel.numel()), "n_swapped": int(rows.numel()), "n_ok_rows": int(ok.sum()), "term": term,
                         "term_logged": bool("along_sup" in T2 and np.isfinite(term)), "total_minus_total_without": float(T2["total"] - Tt["total"]),
                         "n_swapped_dv_tgt_nonzero": int(((y[rows].abs() > 0) & ok[rows]).sum()), "w": float(w), "windows": str(windows)}
                (float(w) * term_g).backward()                                  # the term ALONE (the plan loss was computed, never backpropagated)
                probe["head_grad_term_only"] = _gsum(named, names=head_names)
                probe["n_head_params_zero_grad"] = int(sum(1 for n in head_names if named[n].grad is None or float(named[n].grad.abs().sum()) == 0.0))
                probe["control_prior_grad"] = _gsum(named, prefix="prior.")
                probe["control_head_o2_grad"] = _gsum(named, names=o2_names)
                probe["n_control_params"] = {"prior": sum(1 for n in named if n.startswith("prior.")), "head_o.2": len(o2_names), "along_head": len(head_names)}
                m.zero_grad(set_to_none=True)
                asup.clear()
                m.loss(b2, p_gt=0.5, gen=torch.Generator().manual_seed(7))
                t0 = T.along_sup_term(asup.cap[0], y, torch.zeros_like(ok))     # the all-false mask: exactly 0.0
                t0.backward()
                probe["zero_mask_term"] = float(t0)
                probe["zero_mask_head_grad"] = _gsum(named, names=head_names)
                asup.clear()
    finally:
        asup.detach()
    if probe is None:
        probe = {"n_rows": int(bt["kin3"].shape[0]), "n_swapped": 0, "error": f"no row was swapped in {steps} apply calls at p 1.0"}
    allv = np.concatenate(ys) if ys else np.zeros(0)
    lc = {"source": LABEL_SOURCE, "n": int(n_lab), "steps": int(steps), "max_abs_diff": float(maxd), "tol": 1e-5,
          "mean_dv_tgt": float(allv.mean()) if allv.size else float("nan"), "median_abs_dv_tgt": float(np.median(np.abs(allv))) if allv.size else float("nan")}
    return probe, lc
