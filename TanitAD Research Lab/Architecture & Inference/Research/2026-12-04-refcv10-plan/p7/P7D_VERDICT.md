# P7(d) red-light labels: pristine vs patched test verdict (MM, 2026-12-05)

**Verdict: 0 regressions. The package is safe to land.** Every test that passes on the pristine tree also passes on the patched one.

- **Pristine** = an LF export of mirror tip `4125eb0d`. No `stack/` file changed between `4125eb0d` and the landing tip `4f4a8d13` (`git diff --stat` is empty).
- **Patched** = the same export plus the P7(d) package (`p7d_work/package/`).
- **What ran:** 36 test files, each run alone on the dev box CPU (`CUDA_VISIBLE_DEVICES=-1`, gated on >= 6 GB commit headroom).
  - every `test_launch_gate*.py` (the profile-fingerprint tests among them)
  - `test_r10_gate`, `test_r10_bev_gate`, `test_r10_bevsem`
  - `test_r9_e1_bx_arms`, `test_declared_vs_built`, `test_refcv7_eval_loader`
  - `test_r10_light_labels` (patched only, because it is new)

| | pristine | patched |
|---|---|---|
| tests collected | 1,111 | 1,148 (+37 new) |
| pass, fail on the pristine tree | not applicable | 0 regressions |
| fail on the pristine tree, pass on the patched tree | not applicable | 0 |
| `test_r10_light_labels` (new) | not applicable | 37 pass |
| G-DVB registry pin (`test_declared_vs_built`, `test_r9_e1_bx_arms`) | 359, 40 + 42 pass | 361, 40 + 42 pass |

**The one shared failure was environmental, and it is now closed.** `test_launch_gate_d1_build_inputs` failed to collect on both trees with `ImportError: cannot import name 'lr_schedule' from 'tanitad.train' (G:\...\stack\tanitad\train\__init__.py)`.
- **Cause:** the driver ran `python -I`, which ignores `PYTHONPATH`. This test file puts only `stack/scripts` on `sys.path`, so `tanitad` came from the venv's editable install (`__editable__.tanitad-0.0.1.pth`), which points at the dead G: tree.
- **Check that it is limited to this file:** no other log mentions the G: path. A direct probe resolves `tanitad` to the tree once `stack/` is on the path, which pytest arranges because `tests/` is a package.
- **Re-run:** on both trees, with the tree's `stack`, `stack/scripts`, `taniteval` and root forced first on `sys.path`. Pristine **14 passed**, patched **14 passed** (`logs/{pristine,patched}_d1_fixed.log`).

**The deliberate-regression arms** (the agent's `r10_light_mutations.py`, logs in `package/logs/mutation_*.log`) each turn the suite RED:
- the census patch deleted;
- the override line deleted;
- the G-LIVE check unwired;
- the md5 check off;
- the `n_pos` check off.

**Line endings.** The package's `test_r9_e1_bx_arms.py` is CRLF, while the tested tree and the tip are LF (the same file apart from CR). That file lands from the tested tree. Every other file lands byte-identical to what was tested; the tip stores the four edited `.py` files as CRLF, and so does the package.

**Not covered here:**
- The full NAVSIM label build. It needs the navtrain metric cache for the 99,400 train tokens. That cache exists on Thor only for the 2,089-token sample; the build took 2,941 s for 31 logs. Thor is training A1X-C.
- No launch profile requires the two flags yet, because no arm has a PI go.
