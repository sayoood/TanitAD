import sys
p = sys.argv[1]
s = open(p, newline="").read()


def rep(a, b, cnt=1):
    global s
    assert s.count(a) == cnt, (a, s.count(a))
    s = s.replace(a, b)


# cache validity clauses (three places): speed_v1 | kin_v1 -> LABELLED_KINDS
rep("""a.dagger_label not in ("speed_v1", "kin_v1"):
        raise DG.BankRefused(f"--dagger-label-cache {a.dagger_label_cache!r} is valid only with --dagger-label speed_v1 | kin_v1 (this""",
    """a.dagger_label not in DR.LABELLED_KINDS:
        raise DG.BankRefused(f"--dagger-label-cache {a.dagger_label_cache!r} is valid only with --dagger-label speed_v1 | kin_v1 | recov_v1 (this""")
rep("""    if a.dagger_label in ("speed_v1", "kin_v1"):                                                 # --dagger-label speed_v1 / kin_v1: the labeller""",
    """    if a.dagger_label in DR.LABELLED_KINDS:                                                      # --dagger-label speed_v1 / kin_v1 / recov_v1: the labeller""")
rep("""        else:
            res = DR.label_bank(bank.a, bank.ci, J["clip"], read_clip, log=print)
""", """        elif a.dagger_label == "recov_v1":                                                       # RECOVV1: the V1 pose-recovery labeller on ok + off-route records; attach_recovery(kind="recov_v1") widens the eligible index
            res = DR.recov_label_bank(bank.a, bank.ci, J["clip"], read_clip, log=print)
        else:
            res = DR.label_bank(bank.a, bank.ci, J["clip"], read_clip, log=print)
""")
rep("""        else:
            bank.attach_recovery(res["slot"], res["label"], res["status_counts"])                 # the line that attaches the labels (the eligible index is unchanged)""",
    """        elif a.dagger_label == "recov_v1":
            bank.attach_recovery(res["slot"], res["label"], res["status_counts"], kind="recov_v1")   # RECOVV1: attaches the labels AND re-indexes the eligible set to ok | labelled
        else:
            bank.attach_recovery(res["slot"], res["label"], res["status_counts"])                 # the line that attaches the labels (the eligible index is unchanged)""")
rep("""        if a.dagger_label not in ("speed_v1", "kin_v1"):
            bad.append(f"--dagger-label-cache {a.dagger_label_cache!r} is declared with --dagger-label {a.dagger_label!r}: it is valid only with speed_v1 | kin_v1")""",
    """        if a.dagger_label not in DR.LABELLED_KINDS:
            bad.append(f"--dagger-label-cache {a.dagger_label_cache!r} is declared with --dagger-label {a.dagger_label!r}: it is valid only with speed_v1 | kin_v1 | recov_v1")""")
rep("""dag.bank.label_kind in ("speed_v1", "kin_v1") else ()""", """dag.bank.label_kind in DR.LABELLED_KINDS else ()""")
rep("""dag.bank.label_kind in ("speed_v1", "kin_v1"):   # --dagger-label speed_v1 / kin_v1 only""", """dag.bank.label_kind in DR.LABELLED_KINDS:   # --dagger-label speed_v1 / kin_v1 / recov_v1 only""") if False else None
rep("""dag.bank.label_kind in ("speed_v1", "kin_v1"):   # --dagger-label speed_v1 / kin_v1 only""", """dag.bank.label_kind in DR.LABELLED_KINDS:   # --dagger-label speed_v1 / kin_v1 / recov_v1 only""")
open(p, "w", newline="").write(s)
print("ok")
