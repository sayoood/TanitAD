p = r'E:\Projects\TanitAD-artifacts\mm\seq\run_vdac_hc40_retry.cmd'
body = (r'@echo off' '\n'
        r'set "PATH=C:\Program Files\Git\usr\bin;%PATH%"' '\n'
        r'"C:\Program Files\Git\usr\bin\bash.exe" /e/Projects/TanitAD-artifacts/mm/seq/vdac_hc40_retry.sh >> E:\Projects\TanitAD-artifacts\mm\seq\vdac_hc40_retry_stdout.log 2>&1 < NUL' '\n')
with open(p, 'w', newline='\r\n') as f:
    f.write(body)
print(open(p, 'rb').read())
