# Build note: the TanitAD-4B paper, version 12 (2026-12-05)

Source: `base_v11.tex` (a copy of `v11/tanitad_4b_paper.tex`, the patched v11 source; v11 is not edited). `patch_tex_v12.py` (`ok edits 6`, each edit asserted once) inserts `frag_v12_main.tex` (subsection 8.16, nine paragraphs, one figure) before the clip-count subsection, one row of the headline table (`frag_v12_t1row.tex`), `graphicx`, and sets the headline table across both columns.
Rows covered: 205 to 223, 230, 231, 233 to 237, 239 to 250, 252, 253, and note N1 (row 254, landing). Not found in the register on the tip or in `GAC_ROWS_*.md`: 224 to 229, 232, 238, 251 (not written, nothing guessed).
Numbers: `check_numbers_v12.py` (tokens against ROW205..254.md, 91 values re-read from the result JSONs, ids once each in the source, banned words): 0 not found, 0 failures. ROW254.md is generated from `RESULT_ADD175_N1.json`.
Figure: `make_fig_encforest.py` (matplotlib of venvs/tanitad) reads `RESULT_ADD175_N1.json`; output `figs/fig_encforest.pdf`.
Table fault found: the headline table (printed as Table 2, page 11) was taller than the page in v11, so its last rows were cut at the page foot. v12 prints it as `table*` and it fits on page 11 with the new row.
Engine: Tectonic 0.17.0, rc 0, 61 pages (v11 r204: 59), 0 overfull boxes, 0 undefined references. PDF: `tanitad_4b_paper_r254.pdf`.
Not updated: the status paragraphs (established, not met, running or queued) still end at row 204.

## Status paragraph (coordinator, 2026-12-05T22:25:06Z)
frag_v12_status.tex added after \subsection{Status of the study} (patch edit 7). Rebuild: Tectonic rc 0, 0 overfull, 0 undefined; check_numbers_v12 not-in-rows 0, json-fails 0. PDF tanitad_4b_paper_r254.pdf sha256 762e458ccf913d4ae8cd06f06db350bf9d0eb7cab92fee61b7552a03ccf704c5.
