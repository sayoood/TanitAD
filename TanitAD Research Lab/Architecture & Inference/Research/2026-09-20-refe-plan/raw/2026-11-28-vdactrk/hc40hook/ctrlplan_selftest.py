import importlib.util, os, sys, numpy as np
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hc40_heads_dump as H   # import test: b6_forward/b6_lib resolve
VD = H.load_vdt()
z = np.load(H.REF)
ref = {"token": z["token"], "logits": z["s_plan"], "pick": z["k_ship"], "proposals": z["props8"], "s_plan": z["s_plan"], "k_ship": z["k_ship"]}
idx = np.arange(100, 160)
tok = [str(t) for t in z["token"][idx]]
ok = VD.ctrl_plan(tok, z["s_plan"][idx], z["k_ship"][idx], z["props8"][idx], ref, ref)
lg = z["s_plan"][idx].copy(); lg[3, 0, 0] = np.nextafter(lg[3, 0, 0], np.float32(9))
bad = VD.ctrl_plan(tok, lg, z["k_ship"][idx], z["props8"][idx], ref, ref)
miss = VD.ctrl_plan(["nope"] + tok[1:], z["s_plan"][idx], z["k_ship"][idx], z["props8"][idx], ref, ref)
print("identical ->", ok["pass_bit_identical"], "| one-ulp ->", bad["pass_bit_identical"], "| unknown token ->", miss["pass_bit_identical"])
assert ok["pass_bit_identical"] and not bad["pass_bit_identical"] and not miss["pass_bit_identical"]
print("CTRLPLAN_SELFTEST_OK")
