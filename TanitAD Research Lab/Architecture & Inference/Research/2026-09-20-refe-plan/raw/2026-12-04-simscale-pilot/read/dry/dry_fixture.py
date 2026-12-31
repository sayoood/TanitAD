#!/usr/bin/env python3
"""FIXTURE for the SSPOOL navtest stage: a 20-token world with a tiny REAL REFe and a FAKE planner, CPU only, nothing of the real navtest.  ADAPTED from level2/navtest/dry/dry_fixture.py.  Used by the tests and the DRY chain.

  dry_fixture.py build --root <dir> [--null-cv] [--comp-c1] [--no-s1]   the world: pod-run dir (cv_select per arm, step checkpoints), data dir (banked 'C1' seam / proposals / tables / CSVs), Level 2's files, reader config
        default: SS_s0 CV-eligible at 500, SS_s1 at 250, L2p_s0 at 250 (comparator = L2p), L2p_s1 at 500; Level 2 NULL-CV (read_L2.json NULL-CV, both cv steps 0) => D_dev POOL form
        --null-cv: SS_s0 chose step 0 | --comp-c1: L2p_s0 chose step 0 (comparator = C1) | --no-s1: SS_s1 / L2p_s1 'NOT TRAINED (R7)'
  dry_fixture.py seam  --fx <fx dir> --out <dir> --scorer LABEL=ckpt::ARM ... --scorer-precision fp32     the seam pass: the REAL ssp_select.install on the fake planner
  dry_fixture.py score --fx <fx dir> --name ss_s0 --data <data dir> --picks <picks.npz>                    stand-in for the pinned harness: a CSV from the table at the arm's pick
Everything here is labelled REHEARSAL by the reader (config 'rehearsal').  The harness stand-in agrees with the tables by construction: a CTRL-T(c) PASS on the fixture says nothing about the real harness.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
READ = HERE.parent
sys.path.insert(0, str(READ))
import numpy as np  # noqa: E402

import ssp_nav_common as NC  # noqa: E402

BUILD = NC.BUILD
sys.path.insert(0, str(BUILD))
C, D = NC.C, NC.D
N_TOK, N_LOG = 20, 4
NAV_IDX = [1, 4, 6, 9, 11, 14, 16, 19]                    # the fixture's stand-in for to_navsim: 8 of the 20 poses
COLS = {"nc": "no_at_fault_collisions", "dac": "drivable_area_compliance", "ep": "ego_progress", "ttc": "time_to_collision_within_bound", "c": "comfort", "ddc": "driving_direction_compliance", "pdms": "score"}


def tokens():
    return [f"{i:02x}{(i * 37) % 256:02x}" + "a1" * 6 for i in range(N_TOK)]


def logs():
    return [f"2021.06.{(i % N_LOG) + 1:02d}.00.00.00_veh-35_{(i % N_LOG):05d}_{(i % N_LOG) + 100:05d}" for i in range(N_TOK)]


class _Scn:
    def __init__(self, t):
        self._initial_lidar_token = t


def fake_planner_module(model):
    """An object with the attribute `REFePlanner`, shaped like refe/planner.py's class for exactly what ssp_select touches: kwargs-only __init__, .model, .infer(ego, img), ._scenario."""
    import types
    import torch

    class REFePlanner:
        def __init__(self, **kw):
            self.model, self.rule, self.select, self._scenario = model, "navsim_v1", "best", None

        def infer(self, ego, img):
            cfg = self.model.cfg
            with torch.no_grad():
                traj, score = self.model(img, ego, torch.zeros(1, 2 * cfg.n_goal_points))
            k = int(NC.picks_from_logits(score[0].numpy()[None])[0])
            return traj[0], score[0], k
    return types.SimpleNamespace(REFePlanner=REFePlanner)


def tiny_c1():
    import tiny
    return tiny.tiny_model(0)


def run_seam_loop(PL, out_dir: Path, name: str, expect_ckpt="fixture://c1"):
    import torch
    m = PL.REFePlanner(checkpoint=expect_ckpt)
    toks = tokens()
    cfg = m.model.cfg
    P8, LG, PK, P20, POSES = [], [], [], [], []
    for i, t in enumerate(toks):
        m._scenario = _Scn(t)
        img = torch.from_numpy(np.random.default_rng(i).random((1, cfg.n_cameras, 3, cfg.img_h, cfg.img_w), dtype=np.float32))
        traj, score, k = m.infer(torch.zeros(1, cfg.ego_dim), img)
        t20 = traj.numpy().astype(np.float32)
        p8 = t20[:, NAV_IDX]
        P8.append(p8); LG.append(score.numpy().astype(np.float32)); PK.append(k); P20.append(t20[k]); POSES.append(p8[k])
    out_dir.mkdir(parents=True, exist_ok=True)
    fp = np.array([hashlib.sha1(t.encode()).hexdigest() for t in toks])
    np.savez(out_dir / "seam.npz", token=np.array(toks), fingerprint=fp, poses=np.stack(POSES), sampling=np.array([8.0, 0.5]), arm=np.array(f"REFe_{name}"))
    np.savez(out_dir / "seam.proposals.npz", token=np.array(toks), fingerprint=fp, proposals=np.stack(P8), logits=np.stack(LG), pick=np.array(PK, np.int64), pick20=np.stack(P20), select=np.array("best"),
             rule=np.array("navsim_v1"), repair_last_heading=np.array(True), ckpt=np.array(expect_ckpt), sampling=np.array([8.0, 0.5]))
    json.dump({"tokens_asked": len(toks), "rows": len(toks), "misses": 0, "ckpt": expect_ckpt, "select": "best", "rule": "navsim_v1", "arm": f"REFe_{name}"}, open(out_dir / "seam.report.json", "w"), indent=1)
    return m


def perturbed_scorer_sd(model, seed: int, scale: float = 0.6):
    import torch
    sc = C.ScorerCopy(model)
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for n, p in sc.named_parameters():
            if n.startswith("score_head."):
                p.add_(scale * torch.randn(p.shape, generator=g))
    return sc.state_dict()


def write_ckpt(path: Path, step: int, models: dict):
    import torch
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"step": step, "models": models, "argv": [], "ckpt_sha256": "fixture"}, path)


def make_tables(root: Path, rng_seed=5):
    g = np.random.default_rng(rng_seed)
    toks, lg = tokens(), logs()
    rows = []
    for i, (t, l) in enumerate(zip(toks, lg)):
        nc = g.choice([0.0, 0.5, 1.0], size=64, p=[.2, .1, .7]); dac = g.choice([0.0, 1.0], size=64, p=[.2, .8]); ttc = g.choice([0.0, 1.0], size=64, p=[.2, .8])
        c = g.choice([0.0, 1.0], size=64, p=[.1, .9]); ddc = g.choice([0.0, 0.5, 1.0], size=64); ep = g.random(64)
        tr = {"nc": nc, "dac": dac, "ep": ep, "ttc": ttc, "c": c, "ddc": ddc, "pdms": nc * dac * (5 * ep + 5 * ttc + 2 * c) / 12.0}
        rows.append({"token": t, "log": l, "pick": 0, "tr": {k: v.tolist() for k, v in tr.items()}, "tp": {k: v.tolist() for k, v in tr.items()}})
    paths = []
    for s in (0, 1):
        p = root / f"full_C1_s{s}of2.jsonl"
        p.write_text("\n".join(json.dumps(r) for r in rows[s::2]) + "\n", encoding="utf-8")
        paths.append(str(p).replace("\\", "/"))
    return paths


def write_csv(path: Path, toks, tables, picks):
    path.parent.mkdir(parents=True, exist_ok=True)
    T = {}
    for p in tables:
        for line in open(p, encoding="utf-8"):
            j = json.loads(line)
            T[j["token"]] = j
    lines = ["token,valid," + ",".join(COLS.values())]
    for t, k in zip(toks, picks):
        lines.append(f"{t},True," + ",".join(repr(float(T[t]["tr"][m][int(k)])) for m in COLS))
    lines.append("average,,")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def cv_json(step, eligible=True, red=False):
    el = [step] if (step and eligible) else []
    d = {"chosen_step": step, "eligible_steps": el, "ctrl_cv": {"pass": True}, "step0_recomputed": {"pass": True}, "ctrl_step0_gain_zero_exactly": True,
         "per_step": {str(s): {"oof_pdms": 70.0 + (0.1 * (s == step))} for s in (0, 250, 500, 1000, 2000)}}
    if red:
        d["ctrl_red"] = {"pass": step == 0}
    return d


def build(root: Path, null_cv=False, comp_c1=False, no_s1=False):
    root.mkdir(parents=True, exist_ok=True)
    run, data, l2 = root / "run", root / "data", root / "l2"
    (run / "markers").mkdir(parents=True, exist_ok=True)
    l2.mkdir(exist_ok=True)
    seams = data / "seams"
    model = tiny_c1()
    PL = fake_planner_module(model)
    run_seam_loop(PL, root / "_banked", "p5c_c1")                                  # the 'banked C1 seam' (no patch)
    seams.mkdir(parents=True, exist_ok=True)
    for src, dst in (("seam.npz", "stage2_p5c_c1.npz"), ("seam.proposals.npz", "stage2_p5c_c1.proposals.npz"), ("seam.report.json", "stage2_p5c_c1.report.json")):
        (seams / dst).write_bytes((root / "_banked" / src).read_bytes())
    (seams / "stage2_p5c_c0.npz").write_bytes((seams / "stage2_p5c_c1.npz").read_bytes())
    (seams / "stage2_p5c_c0.proposals.npz").write_bytes((seams / "stage2_p5c_c1.proposals.npz").read_bytes())
    tabs = make_tables(data)
    bp = np.load(seams / "stage2_p5c_c1.proposals.npz")
    write_csv(data / "score/refe_stage2_p5c_c1/refe_stage2_p5c_c1.csv", [str(t) for t in bp["token"]], tabs, bp["pick"])
    (data / "navtest_full_tokens.json").write_text(json.dumps({"tokens": tokens()}), encoding="utf-8")
    steps = {"ss_s0": (0 if null_cv else 500), "ss_s1": 250, "l2p_s0": (0 if comp_c1 else 250), "l2p_s1": 500}
    seeds = {"ss_s0": 11, "ss_s1": 12, "l2p_s0": 13, "l2p_s1": 14}
    where = {"ss_s0": ("run_ss_s0red", "s0", "ss_s0red_s0"), "ss_s1": ("run_ss_s1", "s1", "ss_s1_s1"), "l2p_s0": ("run_l2p_s0red", "s0", "l2p_s0red_s0"), "l2p_s1": ("run_l2p_s1", "s1", "l2p_s1_s1")}
    for lb, (rd, arm, cvn) in where.items():
        st = steps[lb]
        if lb in ("ss_s1", "l2p_s1") and no_s1:
            (run / f"cv_select_{cvn}.json").write_text("NOT TRAINED (R7)", encoding="utf-8")
            continue
        write_ckpt(run / rd / "ckpt/step00000.pt", 0, {f"{arm}/full": C.ScorerCopy(model).state_dict()})
        if st:
            write_ckpt(run / rd / f"ckpt/step{st:05d}.pt", st, {f"{arm}/full": perturbed_scorer_sd(model, seeds[lb])})
        json.dump(cv_json(st), open(run / f"cv_select_{cvn}.json", "w"))
    json.dump(cv_json(0, red=True), open(run / "cv_select_ss_s0red_red.json", "w"))
    json.dump(cv_json(0, red=True), open(run / "cv_select_l2p_s0red_red.json", "w"))
    # Level 2: NULL-CV, no navtest read (as the real F:/l2_run/navtest/out/read_L2.json today)
    json.dump({"instrument": "l2_navtest_read.py", "outcome": "NULL-CV", "run_stamp": "VALID (no navtest read)"}, open(l2 / "read_L2.json", "w"))
    for k in ("s0", "s1"):
        json.dump({"chosen_step": 0, "eligible_steps": []}, open(l2 / f"cv_select_{k}.json", "w"))
    (run / "inputs").mkdir(exist_ok=True)
    json.dump({"chosen": {"trunk_precision": "fp32", "scorer_precision": "fp32", "tf32": "on"}, "calib": "table"}, open(run / "inputs/PRECISION.json", "w"))
    cfg = {"rehearsal": "FIXTURE (20 tokens, tiny REFe, fake planner, harness stand-in): decides nothing", "n_tokens": N_TOK, "n_logs": N_LOG, "tbl": tabs,
           "tbl_sha": [NC.sha256_file(p) for p in tabs], "csv_c1": str(data / "score/refe_stage2_p5c_c1/refe_stage2_p5c_c1.csv").replace("\\", "/"),
           "csv_c1_sha": NC.sha256_file(data / "score/refe_stage2_p5c_c1/refe_stage2_p5c_c1.csv"), "csv_arm": str(data).replace("\\", "/") + "/score/refe_stage2_{name}/refe_stage2_{name}.csv",
           "csv_lines": N_TOK + 2, "pod_run": str(run).replace("\\", "/"), "dev_controls": {}, "oof_paired": None,
           "l2_read": str(l2 / "read_L2.json").replace("\\", "/"), "l2_cv": {"s0": str(l2 / "cv_select_s0.json").replace("\\", "/"), "s1": str(l2 / "cv_select_s1.json").replace("\\", "/")}}
    json.dump(cfg, open(root / "config.json", "w"), indent=1)
    return cfg


def gate_args(run: Path, l2: Path):
    """The `--arm` / red / l2 arguments of `ssp_nav_arms.py gate` for the fixture world (the chain builds the same from its own paths)."""
    a = []
    for lb, rd, arm, cvn in (("ss_s0", "run_ss_s0red", "s0", "ss_s0red_s0"), ("ss_s1", "run_ss_s1", "s1", "ss_s1_s1"), ("l2p_s0", "run_l2p_s0red", "s0", "l2p_s0red_s0"), ("l2p_s1", "run_l2p_s1", "s1", "l2p_s1_s1")):
        a += ["--arm", f"{lb},{run / rd},{arm},{run / ('cv_select_' + cvn + '.json')}"]
    return a + ["--cv-ss-red", str(run / "cv_select_ss_s0red_red.json"), "--cv-l2p-red", str(run / "cv_select_l2p_s0red_red.json"), "--l2-read", str(l2 / "read_L2.json")]


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build"); b.add_argument("--root", required=True); b.add_argument("--null-cv", action="store_true"); b.add_argument("--comp-c1", action="store_true"); b.add_argument("--no-s1", action="store_true")
    s = sub.add_parser("seam"); s.add_argument("--fx", required=True); s.add_argument("--out", required=True); s.add_argument("--scorer", action="append", required=True); s.add_argument("--scorer-precision", default="fp32")
    c = sub.add_parser("score"); c.add_argument("--fx", required=True); c.add_argument("--name", required=True); c.add_argument("--data", required=True); c.add_argument("--picks", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "build":
        build(Path(a.root), a.null_cv, a.comp_c1, a.no_s1)
        print("ZZFX_BUILD_OK", a.root)
        return 0
    if a.cmd == "seam":
        import ssp_select as SEL
        out = Path(a.out)
        model = tiny_c1()
        PL = fake_planner_module(model)
        ns = argparse.Namespace(scorer=a.scorer, scorer_precision=a.scorer_precision, dump=str(out / "l2_dump.npz"))
        st = SEL.State(ns)
        SEL.install(ns, st, PL)
        run_seam_loop(PL, out, "ss_c1pass")
        SEL.write_dump(ns, st, {"fixture": "dry_fixture.py"}, 0)
        print("ZZFX_SEAM_OK")
        return 0
    if a.cmd == "score":
        data = Path(a.data)
        pk = np.load(a.picks)
        tabs = sorted(str(p) for p in data.glob("full_C1_s*of2.jsonl"))
        write_csv(data / f"score/refe_stage2_{a.name}/refe_stage2_{a.name}.csv", [str(t) for t in pk["token"]], tabs, pk["k_" + a.name])
        print("ZZFX_SCORE_OK", a.name)
        return 0


if __name__ == "__main__":
    sys.exit(main())
