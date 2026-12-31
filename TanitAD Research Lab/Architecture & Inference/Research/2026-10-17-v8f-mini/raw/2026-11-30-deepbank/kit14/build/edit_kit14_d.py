"""edit_kit14_d.py -- the .cmd files: `echo RC %ERRORLEVEL%> file` (no blank before `>`, so the rc file reads exactly `RC <n>`), the records cmd renders the arms' trial argv first, and every .cmd gets CRLF line ends.
usage: edit_kit14_d.py [KIT_DIR]"""
import glob, os, sys

K = (sys.argv[1] if len(sys.argv) > 1 else "F:/TanitAD-scratch/rollhist/deepbank/kit14").replace("\\", "/") + "/"


def rd(f):
    return open(K + f, encoding="utf-8", newline="").read().replace("\r\n", "\n")


def wr(f, s):
    open(K + f, "w", encoding="utf-8", newline="").write(s.replace("\n", "\r\n"))


s = rd("run_bsm_chain.cmd")
a = "echo RC %ERRORLEVEL% > C:\\Users\\Admin\\deepbank\\bsm_chain.rc"
assert s.count(a) == 1
wr("run_bsm_chain.cmd", s.replace(a, "echo RC %ERRORLEVEL%> C:\\Users\\Admin\\deepbank\\bsm_chain.rc"))
s = rd("run_bsm_records.cmd")
a = "echo RC %ERRORLEVEL% > F:\\TanitAD-scratch\\rollhist\\deepbank\\kit14\\records_assemble.rc"
assert s.count(a) == 1
s = s.replace(a, "echo RC %ERRORLEVEL%> F:\\TanitAD-scratch\\rollhist\\deepbank\\kit14\\records_assemble.rc")
b = "C:\\Users\\Admin\\venvs\\tanitad\\Scripts\\python.exe -u -I F:\\TanitAD-scratch\\rollhist\\deepbank\\kit14\\bsm_records.py eval"
assert s.count(b) == 1
s = s.replace(b, "C:\\Users\\Admin\\venvs\\tanitad\\Scripts\\python.exe -u -I F:\\TanitAD-scratch\\rollhist\\deepbank\\kit14\\bsm_argv.py render --out-dir F:\\TanitAD-scratch\\rollhist\\deepbank\\kit14\\records\\arms < NUL > F:\\TanitAD-scratch\\rollhist\\deepbank\\kit14\\records_arms.log 2>&1\n" + b)
wr("run_bsm_records.cmd", s)
for p in glob.glob(K + "*.cmd"):
    f = os.path.basename(p)
    wr(f, rd(f))
print("cmd files:", sorted(os.path.basename(p) for p in glob.glob(K + "*.cmd")))
