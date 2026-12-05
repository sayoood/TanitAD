"""Render one page region of a PDF to PNG (read-only helper for the gap investigation)."""
import sys

import fitz

pdf, page_no, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
doc = fitz.open(pdf)
page = doc[page_no - 1]
pix = page.get_pixmap(dpi=150)
pix.save(out)
print(out, pix.width, pix.height)
