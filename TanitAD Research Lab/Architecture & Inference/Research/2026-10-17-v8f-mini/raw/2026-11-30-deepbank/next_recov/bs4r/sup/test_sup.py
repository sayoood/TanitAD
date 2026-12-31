import os, sys
sys.path.insert(0, "C:/Users/Admin/deepbank/sup")
import sup


def drive(tmp, monkeypatch, steps, ended=None, max_stuck=3):
    """steps: list of (rc, adds) per launch"""
    monkeypatch.setattr(sup, "S", str(tmp)); seen = []
    def run():
        rc, adds = steps[len(seen)]; seen.append(rc)
        if adds: (tmp / f"o{len(seen)}.npz").write_text("x" * len(seen))
        return rc
    st = sup.supervise("t", [], [str(tmp)], [str(tmp) + "/*.npz"], ended or (lambda rc, t0: "OK" if rc == 0 else None), max_stuck, run=run, sleep=lambda s: None)
    return st, len(seen)


def test_goes_on_while_there_is_progress_and_ends_on_success(tmp_path, monkeypatch):
    assert drive(tmp_path, monkeypatch, [(1, True), (1, False), (1, False), (120, True), (1, False), (0, False)]) == ("OK", 6)


def test_three_launches_without_progress_end_it(tmp_path, monkeypatch):
    assert drive(tmp_path, monkeypatch, [(1, True), (1, False), (1, False), (1, False), (0, False)]) == ("STOP_NO_PROGRESS", 4)


def test_read_end_states(tmp_path, monkeypatch):
    monkeypatch.setattr(sup, "H", str(tmp_path)); (tmp_path / "bs4r").mkdir(); p = tmp_path / "bs4r" / "BS4.done"
    assert sup.read_ended(0, 0) == "READS_DONE" and sup.read_ended(1, 0) is None                       # it died: no marker
    for s, final in (("STOP_REPLAY BS4_s0", False), ("STOP_STEP x rc 1", False), ("STOP_P0 (sha)", True), ("STOP_READ rc 2 name BLOCKED", True), ("STOP_F_DISK_LOW 1.0", True), ("STOP_CHAIN_RC bad", True)):
        p.write_text("2026-12-13T00:00:00Z " + s + "\n")
        assert (sup.read_ended(1, os.path.getmtime(p) - 1) == s) is final and (sup.read_ended(1, os.path.getmtime(p) - 1) is None) is (not final)
    assert sup.read_ended(1, os.path.getmtime(p) + 100) is None                                         # a marker from before this launch is not this launch's end


def test_waits_for_a_missing_drive(tmp_path, monkeypatch):
    monkeypatch.setattr(sup, "S", str(tmp_path)); f = tmp_path / "late"; n = []
    def sleep(s):
        n.append(s)
        if len(n) == 3: f.write_text("x")
    sup.wait_drives([str(f)], sleep=sleep)
    assert n == [15, 15, 15, 30] and "waiting for" in (tmp_path / "sup.log").read_text()
