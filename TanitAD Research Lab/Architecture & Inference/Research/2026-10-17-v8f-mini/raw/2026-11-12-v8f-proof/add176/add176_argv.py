#!/usr/bin/env python3
"""add176_argv.py -- card ADD176: INT_s<b>.argv.json from ADD156's CTL_s<b>.argv.json (pod: /workspace/v8proof/run/argv/) with ONLY --cache-dir and --out changed (asserted by
add176_core.argv_for_int; every other token, including the bank, init checkpoint, seeds and steps, is byte for byte the control's).
  python add176_argv.py --b 0 --cache-dir /workspace/v8proof/add176/cache_int --out-root /workspace/v8proof/add176/run --dest /workspace/v8proof/add176/argv
"""
import argparse, json, os, sys
sys.dont_write_bytecode = True
_H = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
if _H not in sys.path:
    sys.path.insert(0, _H)
import add176_core as K


def render(ctl_path, b, cache_dir, out_root, arm="INT"):
    """arm INT (the parent card) or CTLr (AM1): the control's argv with only --cache-dir and --out changed."""
    ctl = json.load(open(ctl_path))
    d = K.argv_for_arm(ctl, cache_dir, f"{out_root}/{arm}_s{b}/train", arm)
    assert d["run"] == f"{arm}_s{b}", d["run"]
    return d


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--b", type=int, required=True); ap.add_argument("--cache-dir", required=True); ap.add_argument("--out-root", required=True)
    ap.add_argument("--dest", required=True); ap.add_argument("--ctl-dir", default="/workspace/v8proof/run/argv"); ap.add_argument("--arm", default="INT", choices=sorted(K.ARMS))
    a = ap.parse_args()
    d = render(f"{a.ctl_dir}/CTL_s{a.b}.argv.json", a.b, a.cache_dir, a.out_root, a.arm)
    os.makedirs(a.dest, exist_ok=True)
    json.dump(d, open(f"{a.dest}/{a.arm}_s{a.b}.argv.json", "w"), indent=1)
    print(f"{a.arm}_s{a.b}: argv sha256 {K.argv_sha256(d['argv'])}")
