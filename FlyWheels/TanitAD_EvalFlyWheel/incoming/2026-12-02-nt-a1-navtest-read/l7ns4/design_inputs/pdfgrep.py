"""Print page-tagged lines of a PDF that match any of the given regexes (with 1 line of context)."""
import re
import sys

import pypdf

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
path = sys.argv[1]
pats = [re.compile(p, re.I) for p in sys.argv[2:]]
r = pypdf.PdfReader(path)
for pi, page in enumerate(r.pages[:12]):
    lines = (page.extract_text() or "").splitlines()
    for i, ln in enumerate(lines):
        if any(p.search(ln) for p in pats):
            ctx = " / ".join(lines[max(0, i - 1): i + 2])
            print(f"p{pi + 1}: {ctx[:300]}")
