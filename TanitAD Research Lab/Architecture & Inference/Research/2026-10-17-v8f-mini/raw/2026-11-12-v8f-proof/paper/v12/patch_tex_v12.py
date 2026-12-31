# patch_tex_v12.py -- paper version 12: register rows 205 to 253 and note N1 (row 254, landing) on top of version 11.
# Reads base_v11.tex (= v11/tanitad_4b_paper.tex, not edited), writes tanitad_4b_paper.tex here. Every edit is asserted to match exactly once.
import io
import sys

BS = chr(92)


def rd(p):
    return io.open(p, encoding="utf-8", newline="").read().replace("\r\n", "\n")


s = rd("base_v11.tex")
n = 0


def once(a, b):
    global s, n
    c = s.count(a)
    if c != 1:
        print("ZZ PATCH-V12 STOP: expected one match, found %d for: %s" % (c, a[:90]))
        sys.exit(2)
    s = s.replace(a, b)
    n += 1


once(BS + "usepackage{xcolor}\n", BS + "usepackage{xcolor}\n" + BS + "usepackage{graphicx}\n")
anchor = BS + "subsection{The read of the lead gap against the number of clips}" + BS + "label{sec:fracscale}"
once(anchor, rd("frag_v12_main.tex") + anchor)
a2 = "(row 121; unbounded executor) & T1-kin " + BS + BS + "\n" + BS + "bottomrule"
once(a2, "(row 121; unbounded executor) & T1-kin " + BS + BS + "\n" + rd("frag_v12_t1row.tex") + BS + "bottomrule")
# The headline table (single column, [!tp]) was taller than the page in version 11: its last rows were cut off at the page foot.
# Version 12 sets it across both columns (table*), where its rows wrap half as often and it fits on one page.
once(BS + "begin{table}[!tp]\n" + BS + "centering\n" + BS + "caption{" + BS + "textbf{Headline results}", BS + "begin{table*}[!tp]\n" + BS + "centering\n" + BS + "caption{" + BS + "textbf{Headline results}")
once(BS + "label{tab:headline}\n" + BS + "small\n" + BS + "begin{tabularx}{" + BS + "columnwidth}", BS + "label{tab:headline}\n" + BS + "small\n" + BS + "begin{tabularx}{" + BS + "textwidth}")
once("N1-REPLICATES & T0 " + BS + BS + "\n" + BS + "bottomrule\n" + BS + "end{tabularx}\n" + BS + "end{table}", "N1-REPLICATES & T0 " + BS + BS + "\n" + BS + "bottomrule\n" + BS + "end{tabularx}\n" + BS + "end{table*}")
once(BS + "subsection{Status of the study}" + BS + "label{sec:status}\n", BS + "subsection{Status of the study}" + BS + "label{sec:status}\n" + rd("frag_v12_status.tex"))
io.open("tanitad_4b_paper.tex", "w", encoding="utf-8", newline="\n").write(s)
print("ok edits", n)
