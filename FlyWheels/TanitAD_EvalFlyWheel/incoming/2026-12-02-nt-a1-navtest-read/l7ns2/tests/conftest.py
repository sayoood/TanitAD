import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BUILD = os.path.dirname(HERE)
for p in (os.path.join(BUILD, "code"), os.path.join(BUILD, "vendor_r8ns_navtrain")):
    if p not in sys.path:
        sys.path.insert(0, p)
