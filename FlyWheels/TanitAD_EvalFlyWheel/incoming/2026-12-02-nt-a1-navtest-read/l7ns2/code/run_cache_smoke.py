#!/usr/bin/env python3
"""run_cache_smoke.py -- drives the UNCHANGED r8ns ``navtrain_cache_score.py`` (vendored) for a SMOKE sample.

The only difference from calling it directly: ``navtrain_cache_score.MIN_TOKENS`` (the "FIXED sample of >= 1,000 tokens" floor of ``load_sample``) is set from
``--min-tokens`` (default 1) so a 20-token smoke is not refused.  Everything else (preflight, overrides, devkit call, verify) is the tool's own.
The full 5,000-token pick passes the real floor and needs no wrapper.

    python run_cache_smoke.py [--min-tokens N] <navtrain_cache_score args ...>
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "vendor_r8ns_navtrain"))
import navtrain_cache_score as CS  # noqa: E402

argv = sys.argv[1:]
mt = 1
if argv[:1] == ["--min-tokens"]:
    mt, argv = int(argv[1]), argv[2:]
CS.MIN_TOKENS = mt
sys.exit(CS.main(argv))
