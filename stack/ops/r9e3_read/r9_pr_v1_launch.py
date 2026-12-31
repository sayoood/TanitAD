"""r9_pr_v1_launch.py -- V1 TRAIN-roll launcher: points run_battery_r7's KIT_EVAL / KIT_LABELS at the TRAIN cache / labels, then runs the E2 launcher unchanged.

WHY (MEASURED 2026-12-06, smoke_train.err): the train remap does re-point the loader's ``targs.eval_cache`` to the train cache, but
``run_battery_r7.roll_one`` builds the r7_roll argv from the MODULE CONSTANTS ``KIT_EVAL`` (eval139) / ``KIT_LABELS`` (eval labels), and
``r7_roll.build_corpus`` refuses when ``--episodes`` != ``targs.eval_cache``: "[refcv6_roll] --episodes ...eval139 is not the run's eval cache ...train-4572".
The child (roll_seed_r8_pf / roll_seed_r7) accepts no ``--episodes`` flag, so the constants must change.  The frozen read tree is not edited: a one-shot import
hook sets the two constants on ``run_battery_r7`` right after it executes (both are read only inside functions, so a post-exec rebind is seen).

USAGE: python -X utf8 r9_pr_v1_launch.py --remap-json <remap_train.json> --launcher <camblind_roll_r9_e2.py> -- <launcher args...>
The cache and labels come from the remap json's ``--eval-cache`` / ``--eval-labels`` (the same file the loader reads), and the launch REFUSES an eval cache/labels.
"""
import importlib.abc
import importlib.util
import json
import os
import runpy
import sys

TARGET = "run_battery_r7"


def read_train_paths(remap_json: str):
    ovr = json.load(open(remap_json, encoding="utf-8"))
    eps, lab = ovr["--eval-cache"], ovr["--eval-labels"]
    if "eval139" in eps or "_eval." in os.path.basename(lab):
        raise SystemExit("[v1-launch] the remap names an EVAL cache/labels -- refusing")
    return eps, lab


class _Loader(importlib.abc.Loader):
    def __init__(self, inner, eps, lab):
        self.inner, self.eps, self.lab = inner, eps, lab

    def create_module(self, spec):
        return self.inner.create_module(spec) if hasattr(self.inner, "create_module") else None

    def exec_module(self, module):
        self.inner.exec_module(module)
        for k in ("KIT_EVAL", "KIT_LABELS"):
            if not hasattr(module, k):
                raise SystemExit(f"[v1-launch] {TARGET}.{k} not found: the battery module changed, refusing to guess")
        module.KIT_EVAL, module.KIT_LABELS = self.eps, self.lab
        print(f"[v1-launch] {TARGET}.KIT_EVAL -> {self.eps}  KIT_LABELS -> {self.lab}", flush=True)


class _Finder(importlib.abc.MetaPathFinder):
    def __init__(self, eps, lab):
        self.eps, self.lab, self.busy = eps, lab, False

    def find_spec(self, name, path, target=None):
        if name != TARGET or self.busy:
            return None
        self.busy = True
        try:
            spec = importlib.util.find_spec(name)
        finally:
            self.busy = False
        if spec is None or spec.loader is None:
            return None
        spec.loader = _Loader(spec.loader, self.eps, self.lab)
        return spec


def main(argv):
    if "--" not in argv or argv[0] != "--remap-json" or argv[2] != "--launcher":
        raise SystemExit("usage: r9_pr_v1_launch.py --remap-json J --launcher E2.py -- <launcher args>")
    remap_json, launcher, rest = argv[1], argv[3], argv[argv.index("--") + 1:]
    eps, lab = read_train_paths(remap_json)
    sys.meta_path.insert(0, _Finder(eps, lab))
    sys.argv = [launcher] + rest
    sys.path.insert(0, os.path.dirname(os.path.abspath(launcher)))
    runpy.run_path(launcher, run_name="__main__")


if __name__ == "__main__":
    main(sys.argv[1:])
