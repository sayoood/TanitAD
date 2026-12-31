"""R10S3 WP10 shim (MM 2026-12-13): NAVSIM lives only in a Python 3.9 venv; tanitad uses @dataclass(slots=True), a keyword of 3.10+. Drops exactly the keywords 3.9 does not know; a no-op on >= 3.10."""
import dataclasses
import sys

if sys.version_info < (3, 10):
    _dc = dataclasses.dataclass

    def dataclass(cls=None, **kw):
        for k in ("slots", "kw_only", "match_args"):
            if k == "kw_only" and kw.get(k):
                raise TypeError("kw_only=True changes behaviour and cannot be dropped on Python 3.9")
            kw.pop(k, None)
        return _dc(cls, **kw) if cls is not None else _dc(**kw)

    dataclasses.dataclass = dataclass
