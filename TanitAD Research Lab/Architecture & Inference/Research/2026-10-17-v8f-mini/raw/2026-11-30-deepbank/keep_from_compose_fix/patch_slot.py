import ast
# 1. run_k.sh: jittered double check of the slot
P = "F:/TanitAD-scratch/compose_fix/tmp/run_k.sh"
t = open(P, encoding="utf-8", newline="").read()
old = 'for i in $(seq 1 720); do n=$(C:/Python314/python.exe C:/Users/Admin/orcread/pytest_runs.py | tr -dc \'0-9\'); [ -n "$n" ] && [ "$n" -lt 2 ] && break; sleep 30; done\n'
assert t.count(old) == 1
new = ('for i in $(seq 1 720); do\n'
       '  n=$(C:/Users/Admin/venvs/tanitad/Scripts/python.exe C:/Users/Admin/orcread/pytest_runs.py | tr -dc \'0-9\')\n'
       '  if [ -n "$n" ] && [ "$n" -lt 2 ]; then   # jittered second look: two pipelines must not both see a free slot at the same instant\n'
       '    sleep $((3 + RANDOM % 10))\n'
       '    n=$(C:/Users/Admin/venvs/tanitad/Scripts/python.exe C:/Users/Admin/orcread/pytest_runs.py | tr -dc \'0-9\')\n'
       '    [ -n "$n" ] && [ "$n" -lt 2 ] && break\n'
       '  fi\n'
       '  sleep 30\n'
       'done\n')
t = t.replace(old, new)
open(P, "w", encoding="utf-8", newline="").write(t)
# 2. run_mutations.py: same
P = "F:/TanitAD-scratch/compose_fix/tmp/run_mutations.py"
t = open(P, encoding="utf-8", newline="").read()
i = t.index("def slot():")
j = t.index("def run(k=")
slot = t[i:j]
new_slot = '''def slot():
    import random
    for _ in range(720):
        n = subprocess.run(["C:/Users/Admin/venvs/tanitad/Scripts/python.exe", "C:/Users/Admin/orcread/pytest_runs.py"], capture_output=True, text=True).stdout.strip()
        if n.isdigit() and int(n) < 2:
            time.sleep(random.uniform(3, 12))                                                          # a jittered second look: two pipelines must not both see a free slot at once
            n = subprocess.run(["C:/Users/Admin/venvs/tanitad/Scripts/python.exe", "C:/Users/Admin/orcread/pytest_runs.py"], capture_output=True, text=True).stdout.strip()
            if n.isdigit() and int(n) < 2:
                return
        time.sleep(30)
    raise SystemExit("ZZNO-SLOT")


'''
t = t[:i] + new_slot + t[j:]
ast.parse(t)
open(P, "w", encoding="utf-8", newline="").write(t)
# 3. pipe_final.sh: capture the rc first
P = "F:/TanitAD-scratch/compose_fix/tmp/pipe_final.sh"
t = open(P, encoding="utf-8", newline="").read()
old = 'echo "finished $(date +%Y-%m-%dT%H:%M:%S)  (assemble rc=$?)" > $D/FINISHED.txt\n'
assert t.count(old) == 1
t = t.replace("assemble.py > $L/assemble.out 2>&1\n", "assemble.py > $L/assemble.out 2>&1\nRC=$?\n").replace(old, 'echo "finished $(date +%Y-%m-%dT%H:%M:%S)  (assemble rc=$RC)" > $D/FINISHED.txt\n')
open(P, "w", encoding="utf-8", newline="").write(t)
print("ok")
