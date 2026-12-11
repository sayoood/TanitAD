"""Repoint the lever-3 tools from C:/Users/Admin/lever3/cache_union to E:/TanitAD-scratch/lever3/cache_union (asserted replacements).
Each file is backed up as <file>.before_cacheE once (deleted after the change is verified)."""
import os, shutil

NEW = "E:/TanitAD-scratch/lever3/cache_union"
K = "F:/TanitAD-scratch/rollhist/lever3/kit/"
B = "F:/TanitAD-scratch/rollhist/lever3/build/"
edits = {
    K + "l3_argv.py": [('"--cache-dir": f"{root}/cache_union"', f'"--cache-dir": "{NEW}"')],
    K + "l3_chain.py": [('"--cache", f"{R}/cache_union", "--join"', f'"--cache", "{NEW}", "--join"'),
                        ('os.path.isfile(f"{R}/cache_union/train/manifest.jsonl")', f'os.path.isfile("{NEW}/train/manifest.jsonl")')],
    K + "bank_gen.py": [("--cache C:/Users/Admin/lever3/cache_union", f"--cache {NEW}")],
    K + "b3_check.py": [('MM_CACHE = "C:/Users/Admin/lever3/cache_union/train/clips"', f'MM_CACHE = "{NEW}/train/clips"')],
    B + "l3_manifest.py": [('CACHE = "C:/Users/Admin/lever3/cache_union/train"', f'CACHE = "{NEW}/train"')],
}
for f, reps in edits.items():
    s = open(f, "rb").read().decode("utf-8")
    for old, new in reps:
        n = s.count(old)
        if f.endswith("l3_chain.py") and old.startswith('"--cache"'):
            assert n >= 1, (f, old, n)
        else:
            assert n == 1, (f, old, n)
        s = s.replace(old, new)
    if not os.path.exists(f + ".before_cacheE"):
        shutil.copyfile(f, f + ".before_cacheE")
    open(f, "wb").write(s.encode("utf-8"))
    print("ok", f, s.count(NEW))
# remaining references to the old root
for f in edits:
    s = open(f, encoding="utf-8").read()
    print(f, "old refs left:", s.count("lever3/cache_union") - s.count("TanitAD-scratch/lever3/cache_union"))
