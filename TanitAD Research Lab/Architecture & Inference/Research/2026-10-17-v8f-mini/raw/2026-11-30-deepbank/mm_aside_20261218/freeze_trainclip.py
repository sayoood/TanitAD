"""freeze_trainclip.py -- write PREREG_TRAINCLIP.md (draft + MM rulings + instrument shas) and its .sha256. Refuses if out/ holds any file."""
import hashlib, os, sys, time
T = "F:/TanitAD-scratch/rollhist/deepbank/next_recov/trainclip"
if os.listdir(T + "/out"):
    sys.exit("out/ is not empty: data exists, no freeze")
if os.path.exists(T + "/PREREG_TRAINCLIP.md"):
    sys.exit("PREREG_TRAINCLIP.md exists already")
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
draft = open(T + "/PREREG_TRAINCLIP_DRAFT.md", encoding="utf-8").read()
head = "# PREREG_TRAINCLIP (FROZEN by the MM"
body = draft.replace("# PREREG (DRAFT, NOT FROZEN, NO SHA):", head + "):", 1)
now = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
files = ["PREREG_TRAINCLIP_DRAFT.md", "SELECTION.json", "grid_trainclip.json", "make_inputs.py", "trainclip_read.py", "selftest_read.py", "run_trainclip.py",
         "argv/BS_s0.txt", "argv/BS_s1.txt", "argv/BS4_s0.txt", "argv/BS4_s1.txt"]
mm = [
    "", f"## MM rulings at the freeze ({now}, before any training-clip replay: out/ empty)",
    "1. Thresholds as proposed above (the PREREG_DVKEY bars 0.25 / 0.30 / 0.10): accepted unchanged.",
    "2. Clips: the corpus part only, by the rule in SELECTION.json. The 10k part is not added: it was encoded by another encoder, so it would mix the clip question with the encoder.",
    "3. Exposure (caveat 1): this read asks 'clips from the arms' training pool against the eval clips', not 'clips the head has seen'. That is a limit of the read; it changes no name.",
    "4. BS4_s1 has no g_fit: its share-closed figure is reported as n/a.",
    "5. It runs only if PREREG_CODECARRY names CODE-NOT, or CODE-PART after the first lever. Under CODE-CARRIES it is not run.",
    "6. Memory: run_trainclip_smoke.cmd first; each step starts at its own cap + 6 GiB free commit (the driver's gate). CPU only.",
    "7. Self-test re-run by the MM at the freeze: selftest_read PASS (CLIPS-CARRY, ROWS-CARRY, BLOCKED by T0).",
    "", "## Instrument files at the freeze (sha256)"]
mm += [f"* {f}: {sha(T + '/' + f)}" for f in files]
txt = body.rstrip("\n") + "\n" + "\n".join(mm) + "\n"
with open(T + "/PREREG_TRAINCLIP.md", "w", encoding="utf-8", newline="\n") as f:
    f.write(txt)
h = sha(T + "/PREREG_TRAINCLIP.md")
with open(T + "/PREREG_TRAINCLIP.sha256", "w", encoding="utf-8", newline="\n") as f:
    f.write(f"{h}  PREREG_TRAINCLIP.md\n")
print(now, h)
