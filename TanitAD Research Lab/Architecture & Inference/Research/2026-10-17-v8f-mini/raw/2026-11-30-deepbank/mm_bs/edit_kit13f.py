K = "F:/TanitAD-scratch/rollhist/deepbank/kit13/"
p = K + "test_bs_chain_dry.py"; s = open(p, encoding="utf-8", newline="").read()
a = "check=None, gpu=False, extra_env=None, ok_rc=(0,)):"
print("stub", s.count(a)); s = s.replace(a, "check=None, gpu=False, extra_env=None, ok_rc=(0,), **_k):")
open(p, "w", encoding="utf-8", newline="").write(s)
p = K + "run_bs_mutants.py"; s = open(p, encoding="utf-8", newline="").read(); nl = "\r\n" if "\r\n" in s else "\n"
a = '    "R03_11_new_tests_not_checked":'
assert s.count(a) == 1
new = [
 '''    "K01_tail_green_reads_the_whole_log": (CHN, [('f.seek(_S0.get(log, 0))', 'f.seek(0)')]),''',
 '''    "K02_train_folder_with_results_is_moved": (CHN, [('    if any(f.endswith(".pt") for f in os.listdir(d)) or (os.path.isfile(lg) and os.path.getsize(lg) > 0):', '    if False:')]),''',
 '''    "K03_trainers_own_log_not_read_for_memory_errors": (CHN, [('        oom = host_oom(log_path, start) or any(', '        oom = host_oom(log_path, start) or False and any(')]),''',
 '''    "K04_a_refused_set_aside_is_ignored": (CHN, [('            if stop:', '            if False:')]),''']
s = s.replace(a, nl.join(new) + nl + a)
open(p, "w", encoding="utf-8", newline="").write(s)
