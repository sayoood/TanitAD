"""Planted faults in the navtest path of hact_data.py and hact_read.py: each must make test_hact_navtest.py fail. Works on tree_mutn, a copy of tree_dev."""
import os, shutil, subprocess, sys
H = "/home/nvidia/hact/"; T = H + "tree_mutn"; PY = sys.executable
if not os.path.exists(T): subprocess.run(["cp", "-al", H + "tree_dev", T], check=True)
D, R = "stack/scripts/hact_data.py", "stack/scripts/hact_read.py"
M = [(D, 'for t in toks for j in (2, 3))', 'for t in toks for j in (1, 2))', "previous frames instead of the present one"),
     (D, 'self.items, self.dir = items, bank_dir', 'self.items, self.dir = items, bank_dir\n        bank_dir = NTR + "frame_bank"', "index of another bank"),
     (D, '[*np.ravel(r["virtual_R_cam_to_lidar"]), *r["f0_sensor2lidar_translation"]]', '[*np.ravel(np.transpose(r["virtual_R_cam_to_lidar"]) * 2), *r["f0_sensor2lidar_translation"]]', "another camera"),
     (D, 'q = xy0[city0 == c]', 'q = xy0', "nearest place in any city"),
     (D, 'if bool(site) != bool(a.basis) or', 'if', "own directions for a new set"),
     (D, 'if (s == "nt") != bool(site):', 'if False:', "places not checked"),
     (D, 'im(tok[i], 2), im(tok[i], 3)', 'im(tok[i], 1), im(tok[i], 2)', "dating looks at the wrong pair"),
     (D, 'min(e["0..0.5"], e["-0.5..0.5"])', 'e["0..0.5"]', "a single late image not seen"),
     (D, 'm = np.array([turn_shift(', 'm = -np.array([turn_shift(', "turn the wrong way round"),
     (R, 'if not gain["lo"] > 0:\n        return "NAVTEST-NO-CARRY"', 'if False:\n        return "NAVTEST-NO-CARRY"', "interval not looked at"),
     (R, 'return "NAVTEST-TRADE" if worse else "NAVTEST-PASS"', 'return "NAVTEST-PASS"', "worse terms ignored"),
     (R, 'for k in ("K1", "K2", "K3", "K4", "K5", "K6")', 'for k in ("K1", "K2", "K3", "K4", "K5")', "K6 ignored"),
     (R, 'if q["token"] in rows or q["valid"] != "True":', 'if q["token"] in rows:', "invalid rows accepted"),
     (R, 'return np.array([rows[t] for t in token.tolist()])', 'return np.array(list(rows.values()))', "official rows in file order"),
     (R, 'knots = P["fan"][i, pk[i]]', 'knots = P["fan"][i, pk]', "plans of other scenes in the official file"),
     (R, 'd = np.abs(ours - theirs)', 'd = np.abs(ours - theirs) * 0.1', "tolerance ten times wider")]
env = dict(os.environ, PYTHONPATH="/home/nvidia/gate_fix_2224/pytest_pkgs", PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="2", CUDA_VISIBLE_DEVICES="")
bad = 0
for f, a, b, name in M:
    s = open(H + "tree_dev/" + f, encoding="utf-8").read(); assert s.count(a) == 1, (s.count(a), name)
    p = f"{T}/{f}"; os.remove(p); open(p, "w", encoding="utf-8").write(s.replace(a, b))
    r = subprocess.run([PY, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", "tests/test_hact_navtest.py"], cwd=T + "/stack", env=env, capture_output=True, text=True)
    last = [l for l in r.stdout.splitlines() if l.startswith("FAILED")][:1]; bad += r.returncode != 1
    print("caught" if r.returncode == 1 else f"MISSED rc {r.returncode}", "|", name, "|", (last or [""])[0][:110], flush=True)
    os.remove(p); shutil.copyfile(H + "tree_dev/" + f, p)
print("ZZMUTN", len(M), "missed", bad)
