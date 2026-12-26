"""MM 2026-12-03: roll_gatek.sh shipped with CRLF endings and the pod bash refused it (set: -: invalid option)."""
def test_pod_scripts_have_no_crlf():
    import glob
    import os
    here = os.path.dirname(os.path.abspath(__file__))
    for p in glob.glob(os.path.join(os.path.dirname(here), "pod", "*.sh")):
        assert b"\r\n" not in open(p, "rb").read(), f"{p} has CRLF line endings (the pod's bash refuses them)"
