"""Append the R10-TGP exemption tests to stack/tests/test_r10_warm_exemptions.py (LF). usage: python add_tgp_tests.py <file>"""
import sys

p = sys.argv[1]
s = open(p, "rb").read().decode("utf-8")
A = "from tanitad.refs import refcv10_wps_resume as WPSR  # noqa: E402\n"
if s.count(A) != 1:
    sys.exit("ANCHOR count %d" % s.count(A))
s = s.replace(A, A + "from tanitad.refs import refcv10_s3_resume as S3R  # noqa: E402\nfrom tanitad.refs import refcv10_tgp as TGP  # noqa: E402\n")
s = s.rstrip("\n") + '''


def test_the_tgp_prefixes_are_the_s3_resume_modules():
    assert tuple(TGP.KEY_PREFIXES) == ("r10_tgp.", "core.decoder.r10_goal_mod.", "core.decoder.r10_goal_sel.")
    assert tuple(S3R._TGP_PREFIXES) == tuple(TGP.KEY_PREFIXES)


def test_r10_tgp_is_admitted_under_the_s3_resume_prefixes(src):
    """R10-H / R10-F (--r10-tgp): the launch gate's G-LIVE smoke warm-starts through --init-from, which refused the 60 TGP keys
    (gate_224b4290c76e_nt-r10s3h-s0, MM 2026-12-18). --init-from must admit exactly the prefixes refcv10_s3_resume admits, and nothing else."""
    T, cfg7, m7, bt, o7, p = src
    cfg8, m8 = R.build(T, False, seed=7)
    setattr(m8, TGP.HEAD_ATTR, torch.nn.Linear(3, 4))
    setattr(m8.core.decoder, TGP.MOD_ATTR, torch.nn.ModuleList([torch.nn.Linear(3, 4)]))
    setattr(m8.core.decoder, TGP.SEL_ATTR, torch.nn.Linear(3, 4))
    assert RIG.r10_exemptions(m8) == tuple(TGP.KEY_PREFIXES)
    rec = RT.warm_start_from(m8, str(p))
    assert sorted(rec["r9_declared_new"]["new_prefixes"]) == sorted(TGP.KEY_PREFIXES) and rec["r9_declared_new"]["n_new_keys"] == 6
    m8.core.decoder.r10_goal_other = torch.nn.Linear(3, 4)
    with pytest.raises(SystemExit, match="NOT refcv8 seams"):
        RT.warm_start_from(m8, str(p))
'''
open(p, "wb").write(s.encode("utf-8"))
print("ADDED", p)
