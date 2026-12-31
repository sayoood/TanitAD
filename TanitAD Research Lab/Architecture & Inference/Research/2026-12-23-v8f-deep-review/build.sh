#!/bin/bash
# Rebuilds index.html; the five literature cells are filled here (verified against the banked PDFs, 2026-12-23).
cd "$(dirname "$0")" || exit 1
"${PY:-/c/Users/Admin/venvs/tanitad/Scripts/python.exe}" -I -X utf8 build_page.py index.html \
 "ACT=No imagined future 87.1, one imagined future per plan 90.5, re-ranking on them 94.1 PDMS. The selector behind 94.1 was tuned with test-set feedback." \
 "WA=91.8 PDMS, and 0.446 in the closed-loop HUGSIM test without training for it. Without future supervision 91.1 against 91.7 EPDMS. V-JEPA 2 as starting encoder 89.5, DINOv3 83.8 EPDMS." \
 "AUTO=91.3 PDMS. Replacing its predicted intent with a fixed one drops it to 52.6." \
 "PWYL=Push-T: flat 9.6 %, hierarchy as trained 24.1 %, after practice from its own states 50.0 %." \
 "FOBA=AntMaze: flat 19.2 %, best released hierarchy 69.0 %, theirs 96.3 %."
