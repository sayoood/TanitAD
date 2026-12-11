import sys
p = sys.argv[1]
s = open(p, newline="").read()


def rep(a, b, cnt=1):
    global s
    assert s.count(a) == cnt, (a, s.count(a))
    s = s.replace(a, b)


rep("    def attach_recovery(self, slot, label, status_counts=None, kin=None):",
    "    def attach_recovery(self, slot, label, status_counts=None, kin=None, kind=None):")
rep("""        if bool((has & (self.reason != OK)).any()):
            raise ValueError("a speed-consistent label on a record the matcher did not pass (reason != ok)")
""", """        if kind not in (None, "recov_v1"):
            raise ValueError(f"attach_recovery kind {kind!r}: only None (speed_v1 / kin_v1, told apart by ``kin``) or 'recov_v1'")
        if kind == "recov_v1":                                                         # RECOVV1: a label may sit on an off-route record; ELIGIBILITY WIDENS to ok | labelled (the re-index below runs on every load path, cache hit or not)
            if kin is not None:
                raise ValueError("recov_v1 carries no kin flags")
            if bool((has & ~np.isin(self.reason, (OK, OFF_LAT, OFF_HEAD))).any()):
                raise ValueError("a recov_v1 label on a record that is neither ok nor off-route (end_edge / nonfinite cannot be labelled)")
        elif bool((has & (self.reason != OK)).any()):
            raise ValueError("a speed-consistent label on a record the matcher did not pass (reason != ok)")
""")
rep("""        self.rl = {"slot": slot, "label": np.asarray(label, np.float64), "has": has, "status_counts": dict(status_counts or {}), "kin": kin}
""", """        self.rl = {"slot": slot, "label": np.asarray(label, np.float64), "has": has, "status_counts": dict(status_counts or {}), "kin": kin, "kind": kind}
        if kind == "recov_v1":
            self._index((self.reason == OK) | has)
""")
rep("""        return "human" if self.rl is None else ("speed_v1" if self.rl.get("kin") is None else "kin_v1")""",
    """        return "human" if self.rl is None else (self.rl["kind"] if self.rl.get("kind") else ("speed_v1" if self.rl.get("kin") is None else "kin_v1"))""")
rep('LABEL_CACHE_KINDS = ("speed_v1", "kin_v1")', 'LABEL_CACHE_KINDS = ("speed_v1", "kin_v1", "recov_v1")')
rep("""    todo = np.flatnonzero(reason == OK)
    for c in np.unique(np.asarray(bank.ci, np.int64)[todo]):""",
    """    todo = np.flatnonzero(np.isin(reason, (OK, OFF_LAT, OFF_HEAD)) if label_kind == "recov_v1" else reason == OK)      # RECOVV1: the off-route records' clips too (they carry labels)
    for c in np.unique(np.asarray(bank.ci, np.int64)[todo]):""")
open(p, "w", newline="").write(s)
print("ok")
