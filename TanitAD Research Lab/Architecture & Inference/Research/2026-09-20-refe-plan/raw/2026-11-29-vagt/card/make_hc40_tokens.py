"""MM 2026-11-29 (D4): the VAGT-TRK HC40 calibration token list = tokens of the B6 HC40 forward dump (F:/vdactrk_hc40_c1/hc40_dump.npz,
3,482 tokens = the HC40 set C1 was forwarded on) that ALSO carry agent labels: the DB store (agentlab/label_store, 13 HC40 logs) or the
pickle store (agentlab/hc40/label_store, 27 logs). Also requires a tracked-score row (F:/vdactrk_trk_hc40/lab/<log>.lab.npz).
Writes HC40_VAGT_TOKENS.txt ("<log> <token>", sorted) and its sha256, plus coverage counts. Read-only on every input."""
import glob, hashlib, json, os
import numpy as np

z = np.load("F:/vdactrk_hc40_c1/hc40_dump.npz", allow_pickle=True)
dump = {(str(l), str(t)) for l, t in zip(z["log"], z["token"])}
logs = sorted({l for l, _ in dump})
lab = {}
for f in glob.glob("F:/vdactrk_trk_hc40/lab/*.lab.npz"):
    lg = os.path.basename(f)[:-len(".lab.npz")]
    lab[lg] = {str(t) for t in np.load(f, allow_pickle=True)["token"]}
agent, src = {}, {}
for root, tag in (("E:/Projects/TanitAD-artifacts/agentlab/label_store/", "db"), ("E:/Projects/TanitAD-artifacts/agentlab/hc40/label_store/", "pkl")):
    for lg in logs:
        p = root + lg + ".npz"
        if os.path.exists(p):
            toks = {str(t) for t in np.load(p, allow_pickle=True)["tokens"]}
            assert lg not in agent, ("log in both stores", lg)
            agent[lg] = toks; src[lg] = tag
sel = sorted((l, t) for l, t in dump if t in agent.get(l, set()) and t in lab.get(l, set()))
txt = "".join(f"{l} {t}\n" for l, t in sel)
open("E:/Projects/TanitAD-artifacts/vagt/card/HC40_VAGT_TOKENS.txt", "w", encoding="utf-8", newline="\n").write(txt)
sha = hashlib.sha256(txt.encode("utf-8")).hexdigest()
rep = {"dump_tokens": len(dump), "dump_logs": len(logs), "logs_with_agent_labels": len(agent),
       "logs_by_store": {"db": sum(1 for v in src.values() if v == "db"), "pkl": sum(1 for v in src.values() if v == "pkl")},
       "selected_tokens": len(sel), "selected_logs": len({l for l, _ in sel}),
       "dropped_no_agent_label": sum(1 for l, t in dump if t not in agent.get(l, set())),
       "dropped_no_tracked_row": sum(1 for l, t in dump if t in agent.get(l, set()) and t not in lab.get(l, set())),
       "sha256": sha}
json.dump(rep, open("E:/Projects/TanitAD-artifacts/vagt/card/HC40_VAGT_TOKENS.json", "w", encoding="utf-8"), indent=1)
print(json.dumps(rep))
