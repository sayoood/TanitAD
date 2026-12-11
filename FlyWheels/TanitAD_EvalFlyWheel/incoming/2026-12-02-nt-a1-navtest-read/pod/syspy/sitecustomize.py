# B_POD system-python mirror of Thor (MM ruling 2026-12-02, AMENDMENT_ACK_X2X3_ADDENDUM2_POD P1 "Thor's versions"):
# Thor's /usr/local/lib/python3.12/dist-packages is EMPTY (ls 2026-12-02); the pod image's holds 259 pip entries (numpy 2.5.4) that
# shadow the Ubuntu apt set (numpy 1.26.4, pandas 2.1.4, scipy 1.11.4) Thor's scorer driver runs on. Drop that one directory for the
# interpreter started through /workspace/r8ns/syspy/bin/python3 only; the pod image itself is untouched (other streams use it).
import sys

_DROP = "/usr/local/lib/python3.12/dist-packages"
sys.path[:] = [p for p in sys.path if p.rstrip("/") != _DROP]
if sys.version_info[:2] == (3, 12):
    try:  # then run Ubuntu's own sitecustomize, as Thor does
        with open("/usr/lib/python3.12/sitecustomize.py", encoding="utf-8") as _f:
            exec(compile(_f.read(), "/usr/lib/python3.12/sitecustomize.py", "exec"))
    except Exception:
        pass
