"""The joint arm of PREREG_HACT2D.md: the mean of two heads' scores for every plan. nt2_joint.py OUT.npz A.npz B.npz   (both heads under the same rule: built-in, or both careful, PREREG_HACT2E.md)"""
import sys
import numpy as np
o, a, b = sys.argv[1:]; x, y = np.load(a), np.load(b); assert np.array_equal(x["token"], y["token"]) and a != b and ("rule" in x) == ("rule" in y); more = {"rule": x["rule"]} if "rule" in x else {}
np.savez(o, token=x["token"], res=(x["res"] + y["res"]) / 2, sub=(x["sub"] + y["sub"]) / 2, prog=(x["prog"] + y["prog"]) / 2, p_ref=(x["p_ref"] + y["p_ref"]) / 2, **more); print("ZZNT2_JOINT", o, len(x["token"]))
