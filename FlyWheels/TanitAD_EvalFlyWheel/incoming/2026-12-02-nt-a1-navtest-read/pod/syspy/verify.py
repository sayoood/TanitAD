import sys

import matplotlib
import numpy
import pandas
import scipy
import yaml

print("PATH_HAS_USR_LOCAL", any("/usr/local/lib/python3.12" in p for p in sys.path))
print("VERS", numpy.__version__, pandas.__version__, scipy.__version__, matplotlib.__version__, yaml.__version__)
print("FILES", numpy.__file__, pandas.__file__, scipy.__file__)
bad = sorted(m for m, v in list(sys.modules.items()) if "/usr/local/" in (getattr(v, "__file__", None) or ""))
print("MODULES_FROM_USR_LOCAL", len(bad), bad[:10])
