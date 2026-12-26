"""Each mutation breaks one mechanism; the named test must go RED. Control: the unmutated file must be GREEN."""
import os, shutil, subprocess, sys
R = "/home/nvidia/hact/stack"; W = "/home/nvidia/hact/mut"; P = "/tanitad/models/hact.py"
shutil.rmtree(W, ignore_errors=True); shutil.copytree(R, W); src = open(R + P).read()
M = [("clean", "", "", "not training_beats and not guards and not imagined_lead_learns"),
     ("goal not detached", "up = g[lv].detach() if self.cfg.down_detach else g[lv]", "up = g[lv]", "rewrite_the_upper"),
     ("lead sign flipped", "d, c, s = track - xy,", "d, c, s = xy - track,", "right_sign"),
     ("copy arm imagines", 'if future == "copy":', 'if future == "never":', "copy_mode"),
     ("future leaks into score", "z0 = [t[:, 0] for t in z]", "z0 = [t[:, 1] for t in z]", "reads_no_future"),
     ("masked frames enter", "tok = zok[:, st::st][:, :h] &", "tok = torch.ones_like(zok[:, st::st][:, :h]) &", "missing_frames"),
     ("target not stopped", "tgt = z[lv][:, st::st][:, :h].detach()", "tgt = z[lv][:, st::st][:, :h]", "compared_with_the_real"),
     ("target is not the future", "tgt = z[lv][:, st::st][:, :h].detach()", "tgt = z[lv][:, st::st][:, :h].detach() * 0", "compared_with_the_real"),
     ("target one step early", "tgt = z[lv][:, st::st][:, :h].detach()", "tgt = z[lv][:, ::st][:, :h].detach()", "compared_with_the_real"),
     ("residual not zero at start", "        nn.init.zeros_(self.res.weight)\n", "", "step0"),
     ("lead query sees plan", 'if c.future == "copy" else None', "if True else None", "through_the_imagined or parameter_counts"),
     ("knock-out ignored", "if name not in off:", "if True:", "knockout"),
     ("swap ignored", "fut = [t[row] for t in fut]", "fut = [t for t in fut]", "copy_mode or through_the_imagined")]
env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="6", PYTHONPATH=W + ":/home/nvidia/gate_fix_2224/pytest_pkgs")
for n, a, b, k in M:
    assert n == "clean" or src.count(a) == 1, (n, src.count(a))
    open(W + P, "w").write(src.replace(a, b) if a else src)
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "-p", "no:cacheprovider", "tests/test_hact.py", "-k", k], cwd=W, env=env, capture_output=True, text=True)
    print(f"{n:28s} rc={r.returncode} {'GREEN' if r.returncode == 0 else 'RED' if r.returncode == 1 else 'BROKEN'}  {r.stdout.strip().splitlines()[-1][:90]}", flush=True)
shutil.rmtree(W)
