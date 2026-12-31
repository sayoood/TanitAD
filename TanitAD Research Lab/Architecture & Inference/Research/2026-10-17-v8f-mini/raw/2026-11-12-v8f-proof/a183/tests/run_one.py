"""run_one.py <orig|new> <out> : run the b2 trainer or the a183 trainer (synthetic, flag off) in THIS fresh process."""
import hashlib, sys, types
from pathlib import Path
A = Path(__file__).resolve().parents[1]
TREE = A / "tree_a183"; SCR = TREE / "stack" / "scripts"
for p in (TREE / "stack", TREE / "taniteval", SCR):
    sys.path.insert(0, str(p))
import torch
torch.set_num_threads(1)
import random, numpy as np
random.seed(123); np.random.seed(123); torch.manual_seed(123)   # the trainer does not seed the global RNGs in --synthetic mode: seed from outside, identically for both
BASE = ["--synthetic", "--batch", "16", "--d", "32", "--n-q", "2", "--kin-mode", "yaw", "--seed", "5", "--arm", "M2b", "--threads", "1", "--warmup", "2", "--log-every", "1", "--ckpt-every", "100", "--steps", "4"]
which, out = sys.argv[1], sys.argv[2]
if which == "orig":
    src = (A / "v8f_mini_train.py.b2orig").read_text(encoding="utf-8")
    assert hashlib.sha256(src.encode()).hexdigest() == "7f93bea73f1d943b3e7ead15e9c682f58bf7acb0c1898a940b963cc1b757aa28"
    m = types.ModuleType("orig"); m.__file__ = str(SCR / "v8f_mini_train.py"); exec(compile(src, m.__file__, "exec"), m.__dict__)
else:
    import v8f_mini_train as m
sys.exit(m.main(["--out", out, *BASE, *sys.argv[3:]]))
