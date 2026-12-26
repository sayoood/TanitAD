"""edit_thin_driver.py -- the drivers import numpy with one BLAS thread (0.7 GB less commit memory); the variable is removed before any child's environment is built, so the measured processes keep theirs."""
import re
R = "F:/TanitAD-scratch/rollhist/deepbank/next_recov"
def once(s, a, b):
    assert s.count(a) == 1, (s.count(a), a[:60]); return s.replace(a, b)
p = R + "/bs4r/run_bs4_read.py"; s = open(p, encoding="utf-8", newline="").read()
m = re.search(r'^import [^\n]*$', s, re.M); print("first import:", m.group(0))
NEW = 'import os as _os\n_had = _os.environ.get("OPENBLAS_NUM_THREADS")\n_os.environ["OPENBLAS_NUM_THREADS"] = "1"          # this driver only (0.7 GB less commit memory); restored below, before any child environment is built\n'
s = s[:m.start()] + NEW + s[m.start():]
s = once(s, "MEM_TRIES, MEM_COOL_S = 40, 120", 'if _had is None:\n    del _os.environ["OPENBLAS_NUM_THREADS"]\nelse:\n    _os.environ["OPENBLAS_NUM_THREADS"] = _had\nMEM_TRIES, MEM_COOL_S = 40, 120')
open(p, "w", encoding="utf-8", newline="").write(s)
p = R + "/bs4r/build/resume_proof.py"; s = open(p, encoding="utf-8", newline="").read()
s = once(s, "import os, shutil, subprocess, sys, time\nimport numpy as np\n", 'import os, shutil, subprocess, sys, time\nos.environ["OPENBLAS_NUM_THREADS"] = "1"\nimport numpy as np\ndel os.environ["OPENBLAS_NUM_THREADS"]          # the children keep the default\n')
open(p, "w", encoding="utf-8", newline="").write(s)
