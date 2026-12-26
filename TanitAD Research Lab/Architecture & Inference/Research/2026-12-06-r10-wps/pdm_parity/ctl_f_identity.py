"""Control (f) of PDM_PARITY_V2.md: the full store's packed `drv` bytes for the 2,089 sampled tokens equal the tested sample store's, token for token. numpy only.
python ctl_f_identity.py SAMPLE_STORE FULL_STORE OUT_JSON"""
import json, sys
import numpy as np

a, b, out = sys.argv[1:4]
za, zb = np.load(a, allow_pickle=False), np.load(b, allow_pickle=False)
ta, tb = [str(t) for t in za["token"]], [str(t) for t in zb["token"]]
ib = {t: i for i, t in enumerate(tb)}
da, db = np.asarray(za["drv"], np.uint8), np.asarray(zb["drv"], np.uint8)
missing = [t for t in ta if t not in ib]
diff = [t for i, t in enumerate(ta) if t in ib and not np.array_equal(da[i], db[ib[t]])]
ma, mb = json.loads(str(za["meta"])), json.loads(str(zb["meta"]))
res = {"n_sample": len(ta), "n_full": len(tb), "missing_in_full": len(missing), "drv_differs": len(diff), "drv_def": [ma.get("drv_def"), mb.get("drv_def")], "identical": not missing and not diff}
json.dump(res, open(out, "w"), indent=1)
print(res)
