"""test_gate_a194.py -- offline check of kit/gate_token_a194.py make: a well-formed HIER selfcheck passes; wrong clips, wrong steps and the ADD11 set are refused."""
import json, os, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
G = os.path.join(HERE, "kit", "gate_token_a194.py")
DAY = "25f7e8af74e9251f1544fe14f39decd70656eb21ebc30102d80e1dd9fabae8c4"


def sc(**kw):
    i = {"batch": 64, "n_clips": 2927, "n_excluded": 0, "train_sha256": DAY, "excluded_sha256": None, "n_windows": 199000}
    i.update(kw.pop("info", {}))
    d = {"declared_vs_built": "PASS", "live": {"pass": True, "control_prior_grad_sum": 0.0, "unexpected_dead": []}, "levers": {"o_interface": "full", "dagger_p": 0.0},
         "steps_total": 4 * -(-199000 // 64), "info": i, "argv_sha": "x"}
    d.update(kw)
    return d


def make(d):
    t = tempfile.mkdtemp()
    json.dump(d, open(f"{t}/sc.json", "w"))
    open(f"{t}/argv.txt", "w").write("--arm\nM2b\n--out\nX\n")
    r = subprocess.run([sys.executable, "-I", G, "make", "--selfcheck", f"{t}/sc.json", "--argv-file", f"{t}/argv.txt", "--out", f"{t}/tok.json", "--kind", "HIER",
                        "--commit", "3e264bbf", "--commit-verified", "true"], capture_output=True, text=True)
    return r.returncode, r.stdout.strip()[:200]


cases = {"good": (sc(), 0), "wrong_clips": (sc(info={"n_clips": 4512}), 1), "wrong_steps": (sc(steps_total=19164), 1),
         "add193_set": (sc(info={"train_sha256": "2d8b87b5bc9e1ea22d61a2c424eb737e6e63497204a7d0e5d0d336b3485b9d3f"}), 1), "add11_set": (sc(info={"train_sha256": "37f4f9ee468e0872134074a82d63c2915458596fdbcf3d0fcf5b09f1fe0d8cc1"}), 1)}
ok = True
for k, (d, want) in cases.items():
    rc, out = make(d)
    print(k, rc, "OK" if rc == want else "WRONG", out)
    ok &= rc == want
sys.exit(0 if ok else 1)
