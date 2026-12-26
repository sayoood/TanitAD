"""add176_gate.py -- card ADD176 control c2 (the arm reads what it says): a gate token per INT run that binds the INT cache's manifest sha256.

It wraps the v8proof chain's own gate (pod_chain.py's selfcheck -> PASS.json: argv sha256 + tree shas + selfcheck.json sha256) and ADDS the manifest binding. It does not edit
launch_gate.py or the pinned tree. The token is minted by ``mint`` only from a selfcheck that PASSED; ``verify`` recomputes everything from disk:

  * the argv's sha256 equals the token's;
  * the token's tree shas equal the tree's files now;
  * the token's selfcheck_sha256 equals selfcheck.json now, and that file says SELFCHECK PASS (declared_vs_built PASS, live pass);
  * ``--cache-dir``'s train/manifest.jsonl sha256 equals the manifest sha256 bound in the token  <- c2's deliberate regression: INT's argv pointed at cache_union FAILS here;
  * the bound manifest is not cache_union's (an INT token that binds the control's manifest is refused: the arm would read what it does not say);
  * the manifest's clips are all present as files in --cache-dir.
"""
import hashlib, json, os, sys
sys.dont_write_bytecode = True
_H = os.path.dirname(os.path.abspath(__file__)).replace("\\", "/")
if _H not in sys.path:
    sys.path.insert(0, _H)
import add176_core as K

CACHE_UNION = "/workspace/v8proof/cache_union"


def flag_value(argv, flag):
    return argv[argv.index(flag) + 1]


def manifest_path(cache_dir):
    return f"{cache_dir}/train/manifest.jsonl"


def manifest_sha(cache_dir):
    return K.sha256_file(manifest_path(cache_dir))


def selfcheck_ok(sc_json_path):
    sc = json.load(open(sc_json_path))
    return ("PASS" in str(sc.get("declared_vs_built", "")).upper()) and bool((sc.get("live") or {}).get("pass"))


def manifest_encoders(cache_dir):
    """The set of encoder names the manifest's ``int`` records carry (AM1: INT = E1_s0, CTLr = E0); None for a row without one."""
    return {(r.get("int") or {}).get("encoder") for r in K.read_manifest(manifest_path(cache_dir))}


def mint(run_argv, selfcheck_json, tree_shas, out_path, cache_union=CACHE_UNION, arm=None, others=()):
    """run_argv: {'run','argv'}; returns the token dict (also written). Refuses (ValueError) when the selfcheck did not pass or the run's manifest is cache_union's.
    AM1: ``arm`` (INT or CTLr) is bound into the token and the manifest's ``int`` records must name that arm's encoder; ``others`` = the other arms' cache dirs, whose manifest sha256 the token must not bind."""
    cache = flag_value(run_argv["argv"], "--cache-dir")
    if not selfcheck_ok(selfcheck_json):
        raise ValueError("selfcheck did not PASS (declared_vs_built / live)")
    msha = manifest_sha(cache)
    if os.path.exists(manifest_path(cache_union)) and msha == manifest_sha(cache_union):
        raise ValueError("this run's manifest equals cache_union's: an INT token cannot bind the control's manifest")
    for o in others:
        if os.path.exists(manifest_path(o)) and msha == manifest_sha(o):
            raise ValueError(f"this run's manifest equals the other arm's ({o})")
    if arm is not None and manifest_encoders(cache) != {K.ARMS[arm]["encoder"]}:
        raise ValueError(f"arm {arm}: the manifest names encoders {sorted(map(str, manifest_encoders(cache)))}, expected {K.ARMS[arm]['encoder']}")
    tok = {"arm": arm, "run": run_argv["run"], "PASS": True, "argv_sha256": K.argv_sha256(run_argv["argv"]), "tree_shas": tree_shas,
           "selfcheck_sha256": K.sha256_file(selfcheck_json), "selfcheck_path": selfcheck_json, "cache_dir": cache, "manifest_sha256": msha, "minted": K.stamp()}
    json.dump(tok, open(out_path, "w"), indent=1)
    return tok


def verify(token_path, run_argv, tree_shas_now, cache_union=CACHE_UNION, others=()):
    """-> list of problems (empty = PASS). ``tree_shas_now``: {path: sha} computed by the caller from the tree. ``others``: the other arms' cache dirs (AM1)."""
    pr = []
    tok = json.load(open(token_path))
    if tok.get("arm") is not None and not str(run_argv.get("run", "")).startswith(tok["arm"] + "_"):
        pr.append(f"run {run_argv.get('run')} is not of the token's arm {tok['arm']}")
    if not tok.get("PASS"):
        pr.append("token does not say PASS")
    if tok.get("argv_sha256") != K.argv_sha256(run_argv["argv"]):
        pr.append("argv sha256 differs from the token's")
    if tok.get("tree_shas") != tree_shas_now:
        pr.append("tree shas differ from the token's")
    sp = tok.get("selfcheck_path", "")
    if not os.path.isfile(sp) or K.sha256_file(sp) != tok.get("selfcheck_sha256"):
        pr.append("selfcheck.json missing or changed since the token")
    elif not selfcheck_ok(sp):
        pr.append("selfcheck.json does not say PASS")
    cache = flag_value(run_argv["argv"], "--cache-dir")
    if not os.path.isfile(manifest_path(cache)):
        pr.append(f"no manifest at {manifest_path(cache)}")
    else:
        if manifest_sha(cache) != tok.get("manifest_sha256"):
            pr.append(f"MANIFEST: --cache-dir {cache} has manifest sha256 {manifest_sha(cache)[:12]}, the token binds {str(tok.get('manifest_sha256'))[:12]}")
        for r in K.read_manifest(manifest_path(cache)):
            if not os.path.isfile(f"{cache}/train/{r['file']}"):
                pr.append(f"manifest clip file missing: {r['file']}"); break
    if os.path.exists(manifest_path(cache_union)) and tok.get("manifest_sha256") == manifest_sha(cache_union):
        pr.append("the token binds cache_union's manifest (an INT run must not)")
    for o in others:
        if os.path.exists(manifest_path(o)) and tok.get("manifest_sha256") == manifest_sha(o):
            pr.append(f"the token binds the other arm's manifest ({o})")
    return pr


def deliberate_regressions(tokens, argvs, tree_shas_now, caches, cache_union=CACHE_UNION):
    """AM1 section 4 (c2): for every arm's token, the arm's own argv with --cache-dir pointed at (a) cache_union and (b) every OTHER arm's cache must FAIL the gate, and the failure must
    include the MANIFEST problem (the binding), not only the argv-sha one. ``tokens``: {arm: path}; ``argvs``: {arm: run_argv}; ``caches``: {arm: cache dir}.
    -> {'<arm>@<target>': [problems]}, and the caller requires every list to hold a MANIFEST problem (``all_red``)."""
    out = {}
    for arm, tp in tokens.items():
        targets = {"cache_union": cache_union}
        targets.update({f"{o}'s cache": c for o, c in caches.items() if o != arm})
        for name, tgt in targets.items():
            a = list(argvs[arm]["argv"])
            a[a.index("--cache-dir") + 1] = tgt
            out[f"{arm}@{name}"] = verify(tp, {"run": argvs[arm]["run"], "argv": a}, tree_shas_now, cache_union=cache_union)
    return out


def all_red(regs):
    """Every deliberate regression failed on the manifest."""
    return bool(regs) and all(any(p.startswith("MANIFEST") for p in pr) for pr in regs.values())
