#!/usr/bin/env python3
"""Start-gate check (c): the VAGT-FORECAST build files in the export (refe/, flat) are content-identical to the landed source (vagt/forecast/build/, vagt/chain/vagt_zerograd.py).
usage: python check_c.py <forecast_build_dir> <vagt_chain_dir> <export_refe_dir>
REQUIRED files must exist in the export and match byte for byte (CRLF-only differences are a WARNING; the line-ending-normalised hashes must still be equal).
test files: only the four that are not layout-patched on landing (tests/test_forecast_head, test_forecast_train, test_zg_forecast, test_hist_frames) are required.
rc 0 + ZZFCST_C_OK, rc 1 + ZZFCST_C_FAIL <reasons>."""
import hashlib
import os
import sys

FLAT = ("forecast_train.py", "forecast_head.py", "hist_frames.py", "zg_forecast.py", "HF_POOL_KEYS.txt", "HF_POOL_KEYS.sha256", "HC40_F_READY.txt", "HC40_F_READY.sha256",
        "HC40_F_PROBE_RULE.txt", "HC40_F_PROBE_RULE.sha256")
TESTS = ("test_forecast_head.py", "test_forecast_train.py", "test_zg_forecast.py", "test_hist_frames.py")


def sha(p, norm=False):
    b = open(p, "rb").read()
    if norm:
        b = b.replace(b"\r\n", b"\n")
    return hashlib.sha256(b).hexdigest()


def main():
    build, chain, exp = sys.argv[1], sys.argv[2], sys.argv[3]
    pairs = [(os.path.join(build, f), os.path.join(exp, f), f) for f in FLAT]
    pairs += [(os.path.join(build, "tests", f), os.path.join(exp, "tests", f), "tests/" + f) for f in TESTS]
    pairs += [(os.path.join(chain, "vagt_zerograd.py"), os.path.join(exp, "vagt_zerograd.py"), "vagt_zerograd.py")]
    bad, warn, ok = [], [], 0
    for a, b, f in pairs:
        if not os.path.isfile(a):
            bad.append("%s: absent from the landed source %s" % (f, os.path.dirname(a)))
        elif not os.path.isfile(b):
            bad.append("%s: absent from the export %s" % (f, exp))
        elif sha(a) == sha(b):
            ok += 1
        elif sha(a, True) == sha(b, True):
            ok += 1
            warn.append("%s: differs only in line endings" % f)
        else:
            bad.append("%s: content differs (source %s.. export %s..)" % (f, sha(a)[:12], sha(b)[:12]))
    for w in warn:
        print("WARN", w)
    if bad:
        print("ZZFCST_C_FAIL " + " | ".join(bad))
        return 1
    print("ZZFCST_C_OK %d files identical (%d line-ending warnings)" % (ok, len(warn)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
