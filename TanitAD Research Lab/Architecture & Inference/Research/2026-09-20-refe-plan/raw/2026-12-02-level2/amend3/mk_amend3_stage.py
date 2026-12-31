"""MM 2026-12-03: STAGE (not apply) the PREREG_LEVEL2 Amendment 3 repairs as patched copies of build/ + chain/ files under build_amend3/staged/.
Nothing in build/ or chain/ is touched.  Each replacement asserts its anchor occurs exactly once.  Applied only after the pre-registered diagnostics read
(pos3d_poison.py -> CTRL-REPRO repair; ctrl_pass_diag.py -> CTRL-PASS repair) and AMENDMENT_3_LEVEL2.md is frozen."""
import os
import shutil

SRC = "E:/Projects/TanitAD-artifacts/level2/"
OUT = SRC + "build_amend3/staged/"
os.makedirs(OUT + "build", exist_ok=True)
os.makedirs(OUT + "chain", exist_ok=True)


def patch(rel, reps):
    s = open(SRC + rel, encoding="utf-8", newline="").read()
    crlf = "\r\n" in s
    for old, new in reps:
        if crlf:                                                                  # keep the file's own line endings
            old, new = old.replace("\n", "\r\n"), new.replace("\n", "\r\n")
        assert s.count(old) == 1, (rel, old[:80], s.count(old))
        s = s.replace(old, new)
    open(OUT + rel, "w", encoding="utf-8", newline="").write(s)
    print("staged", rel)


# ---- l2_common.py: clear_model_caches + spread_rows
patch("build/l2_common.py", [(
    'def state_sha256(module) -> str:\n',
    'def clear_model_caches(model) -> int:\n'
    '    """AMENDMENT 3: empty every dict cache on every module; -> the number of entries dropped.\n'
    '    model.py keys _pos3d_cache on the INPUT dtype and the rig, not on the autocast state (model.py:621/639): a frustum built under bf16 autocast\n'
    '    (its `cam_pts @ R.T`, model.py:672, runs in bf16) is reused by every later fp32 forward of the same instance.  MEASURED on the tiny real REFe\n'
    '    (level2/diag_route/POS3D_CPU_MECH.json): fp32-after-bf16 != fresh fp32, and clearing restores bit-exactness."""\n'
    '    n = 0\n'
    '    for m in model.modules():\n'
    '        for k, v in vars(m).items():\n'
    '            if "cache" in k.lower() and isinstance(v, dict):\n'
    '                n += len(v)\n'
    '                v.clear()\n'
    '    return n\n'
    '\n\n'
    'def spread_rows(pool, n: int = 16, n_folds: int = N_FOLDS):\n'
    '    """AMENDMENT 3: the CTRL-PASS fixture spanning EVERY fold (the first rows of each fold in pool order; 16 over 5 folds = 4,3,3,3,3), so every fold\n'
    '    model trains on its own subset.  The built fixture (the first 16 sorted rows) is ALL fold 0: its f0 models never update."""\n'
    '    per = [n // n_folds + (1 if f < n % n_folds else 0) for f in range(n_folds)]\n'
    '    out = []\n'
    '    for f in range(n_folds):\n'
    '        out += [i for i in range(pool.n) if int(pool.fold[i]) == f][:per[f]]\n'
    '    if len(out) != n:\n'
    '        raise ValueError(f"spread_rows: {len(out)} rows, want {n} (a fold has too few rows)")\n'
    '    return np.asarray(out, dtype=np.int64)\n'
    '\n\n'
    'def state_sha256(module) -> str:\n')])

# ---- l2_repro.py: every setting (and the extras) starts from cleared model caches
patch("build/l2_repro.py", [
    ('        applied = C.apply_tf32(tf)                                               # this setting\'s TF32 mode (read back), before its first forward\n'
     '        z = score_tokens(',
     '        applied = C.apply_tf32(tf)                                               # this setting\'s TF32 mode (read back), before its first forward\n'
     '        n_cleared = C.clear_model_caches(model)                                  # AMENDMENT 3: no setting reuses a frustum another setting built\n'
     '        z = score_tokens('),
    ('        m.update({"trunk_precision": t, "scorer_precision": s, "tf32": tf, "batch": int(bt), "tf32_applied": applied, "tf32_applied_after": applied_after})\n',
     '        m.update({"trunk_precision": t, "scorer_precision": s, "tf32": tf, "batch": int(bt), "tf32_applied": applied, "tf32_applied_after": applied_after, "caches_cleared_before": n_cleared})\n'),
    ('    C.apply_tf32(a.tf32)                                                         # back to the declared mode for the descriptive extras\n',
     '    C.apply_tf32(a.tf32)                                                         # back to the declared mode for the descriptive extras\n'
     '    C.clear_model_caches(model)                                                  # AMENDMENT 3\n'),
])

# ---- l2_controls.py pass: --deterministic {on,off} and --fixture {first,spread}, both REQUIRED (no default decides them)
patch("build/l2_controls.py", [
    ('import argparse\nimport json\nimport sys\n', 'import argparse\nimport json\nimport os\nimport sys\n'),
    ('    for f in ("--index", "--ckpt", "--ckpt-sha256", "--calib-table", "--calib", "--device", "--out"):\n        p.add_argument(f, required=True)\n',
     '    for f in ("--index", "--ckpt", "--ckpt-sha256", "--calib-table", "--calib", "--device", "--out"):\n        p.add_argument(f, required=True)\n'
     '    p.add_argument("--deterministic", required=True, choices=("on", "off"), help="AMENDMENT 3: on = torch.use_deterministic_algorithms(True); needs CUBLAS_WORKSPACE_CONFIG=:4096:8 set before CUDA initialises")\n'
     '    p.add_argument("--fixture", required=True, choices=("first", "spread"), help="AMENDMENT 3: first = the first 16 sorted pool rows (all fold 0); spread = l2_common.spread_rows (every fold)")\n'),
    ('    import torch\n    pool = C.Pool(a.index, verify_sha=True, limit=16)\n',
     '    import torch\n'
     '    if a.deterministic == "on":\n'
     '        if os.environ.get("CUBLAS_WORKSPACE_CONFIG") not in (":4096:8", ":16:8"):\n'
     '            raise SystemExit("REFUSED: --deterministic on needs CUBLAS_WORKSPACE_CONFIG=:4096:8 in the environment before CUDA initialises")\n'
     '        torch.use_deterministic_algorithms(True)\n'
     '    pool = C.Pool(a.index, verify_sha=True, limit=(16 if a.fixture == "first" else None))\n'
     '    rows = np.arange(16) if a.fixture == "first" else C.spread_rows(pool, 16)\n'),
    ('    img, cal = get_inputs(np.arange(16))\n    Y = pool.label_array()\n',
     '    img, cal = get_inputs(rows)\n    Y = pool.label_array()[rows]\n'),
    ('    props_t, fold_t = torch.from_numpy(pool.props), torch.from_numpy(pool.fold)\n',
     '    fx_props, fx_fold = np.ascontiguousarray(pool.props[rows]), np.ascontiguousarray(pool.fold[rows])\n'
     '    props_t, fold_t = torch.from_numpy(fx_props), torch.from_numpy(fx_fold)\n'),
    ('Y_arm=Yarm[arm], tok_fold_all=pool.fold, pool_props=pool.props, lr=5e-5,',
     'Y_arm=Yarm[arm], tok_fold_all=fx_fold, pool_props=fx_props, lr=5e-5,'),
    ('    res = {"pass": not mism, "n_models": len(tr.keys), "mismatched_models": mism, "evidence": "MEASURED (real C1, 16 tokens, 2 steps)"}\n',
     '    res = {"pass": not mism, "n_models": len(tr.keys), "mismatched_models": mism, "evidence": "MEASURED (real C1, 16 tokens, 2 steps)",\n'
     '           "deterministic": a.deterministic, "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(), "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),\n'
     '           "fixture": a.fixture, "rows": [int(r) for r in rows], "folds": [int(f) for f in fx_fold], "n_updates": {k: int(tr.n_updates[k]) for k in tr.keys}}\n'),
])

# ---- l2_pre.sh: CTRL-PASS under the Amendment 3 flags, CUBLAS set for that process only
patch("chain/l2_pre.sh", [
    ('PASS_ARGS="pass --index $IDX --ckpt $C1 --ckpt-sha256 $C1_SHA --calib-table $CALIB --calib table --device cuda --out $CT/ctrl_pass_real.json"\n',
     'PASS_ARGS="pass --index $IDX --ckpt $C1 --ckpt-sha256 $C1_SHA --calib-table $CALIB --calib table --device cuda --deterministic on --fixture spread --out $CT/ctrl_pass_real.json"   # AMENDMENT 3\n'),
    ('    (cd "$R" && $PYD l2_controls.py $PASS_ARGS > $RUN/logs/ctrl_pass.log 2>&1)',
     '    (cd "$R" && CUBLAS_WORKSPACE_CONFIG=:4096:8 $PYD l2_controls.py $PASS_ARGS > $RUN/logs/ctrl_pass.log 2>&1)'),
])
