#!/usr/bin/env python3
"""FIXTURE for the Level 3 navtest stage: a 20-token world with a tiny REAL REFe model and a FAKE planner, CPU only, nothing of the real navtest.  Used by the tests and by the DRY chain rehearsal.

  dry_fixture.py build  --root <dir>          the fixture world: run dir, data dir (banked 'C1' seam / proposals / tables / CSVs), reader config, cv files, step checkpoints
  dry_fixture.py seam   --fx <fx dir> --out <dir> --scorer s0=<step file>::s0 ... --scorer-precision fp32     the L2 seam pass: the REAL l2_select.install on the fake planner
  dry_fixture.py score  --fx <fx dir> --name l2_s0 --data <data dir>                                           stand-in for the pinned harness: a CSV from the table at the arm's pick
Everything here is labelled REHEARSAL by the reader (config 'rehearsal').  The harness stand-in agrees with the tables by construction, so a PASS of CTRL-T(c) on the fixture says nothing about the real harness.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
NAVD = HERE.parent
sys.path.insert(0, str(NAVD))
import l3_nav_common as NC  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(NAVD / "tests"))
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
    """An object with the attribute `REFePlanner`, shaped like refe/planner.py's class for exactly what l2_select touches: kwargs-only __init__, .model, .infer(ego, img), ._scenario."""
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
    import tiny3
    return tiny3.tiny_model(0)


def run_seam_loop(PL, out_dir: Path, name: str, expect_ckpt="fixture://c1", only=None):
    """The fake seam driver: for every token, planner.infer, then the seam row = proposals[k] (the executed plan), the proposal dump, and the report.  -> the three files."""
    import torch
    m = PL.REFePlanner(checkpoint=expect_ckpt)
    toks_all = tokens()
    toks = [t for t in toks_all if only is None or t in only]
    gi = {t: i for i, t in enumerate(toks_all)}
    cfg = m.model.cfg
    P8, LG, PK, P20, POSES = [], [], [], [], []
    for t in toks:
        i = gi[t]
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


def member_state(model, seed: int, scale: float = 0.6, lora_scale: float = 0.05, same_as_c1: bool = False):
    """An l3 Member state {scorer, lora, scene_proj}: C1's own (same_as_c1) or C1's with a perturbed score_head and perturbed LoRA A/B."""
    import torch
    import l3_train as L3
    mb = L3.Member(model, L3.Bank(model), False, "cpu")
    if not same_as_c1:
        g = torch.Generator().manual_seed(seed)
        with torch.no_grad():
            for n, p in mb.sc.named_parameters():
                if n.startswith("score_head."):
                    p.add_(scale * torch.randn(p.shape, generator=g))
            for p in mb.lora:
                p.add_(lora_scale * torch.randn(p.shape, generator=g))
    return mb.state()


def write_ckpt(path: Path, step: int, models: dict):
    import torch
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"step": step, "models": models, "argv": [], "ckpt_sha256": "fixture", "format": "l3-v1"}, path)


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


def build(root: Path, null_cv: bool = False, no_s1: bool = False):
    root.mkdir(parents=True, exist_ok=True)
    run, data, fx = root / "run", root / "data", root / "fx"
    (run / "markers").mkdir(parents=True, exist_ok=True)
    seams = data / "seams"
    model = tiny_c1()
    PL = fake_planner_module(model)
    run_seam_loop(PL, root / "_banked", "p5c_c1")                                  # the 'banked C1 seam' (no L2 patch)
    seams.mkdir(parents=True, exist_ok=True)
    for src, dst in (("seam.npz", "stage2_p5c_c1.npz"), ("seam.proposals.npz", "stage2_p5c_c1.proposals.npz"), ("seam.report.json", "stage2_p5c_c1.report.json")):
        (seams / dst).write_bytes((root / "_banked" / src).read_bytes())
    (seams / "stage2_p5c_c0.npz").write_bytes((seams / "stage2_p5c_c1.npz").read_bytes())
    (seams / "stage2_p5c_c0.proposals.npz").write_bytes((seams / "stage2_p5c_c1.proposals.npz").read_bytes())
    tabs = make_tables(data)
    bp = np.load(seams / "stage2_p5c_c1.proposals.npz")
    write_csv(data / "score/refe_stage2_p5c_c1/refe_stage2_p5c_c1.csv", [str(t) for t in bp["token"]], tabs, bp["pick"])
    (data / "navtest_full_tokens.json").write_text(json.dumps({"tokens": tokens()}), encoding="utf-8")
    # step checkpoints: s0 at 500, s1 at 250 (the full-pool models of each arm)
    write_ckpt(run / "l3_seed0/ckpt/step00500.pt", 500, {"s0/full": member_state(model, 11)})
    write_ckpt(run / "l3_seed0/ckpt/step00000.pt", 0, {"s0/full": member_state(model, 0, same_as_c1=True)})
    if not no_s1:
        write_ckpt(run / "l3_seed1/ckpt/step00250.pt", 250, {"s1/full": member_state(model, 12)})
        write_ckpt(run / "l3_seed1/ckpt/step00000.pt", 0, {"s1/full": member_state(model, 0, same_as_c1=True)})
    el0 = [] if null_cv else [500]
    json.dump({"chosen_step": 0 if null_cv else 500, "eligible_steps": el0, "ctrl_cv": {"pass": True}}, open(run / "cv_select_l3_s0.json", "w"))
    json.dump({"status": "NOT TRAINED (Amendment 1 sec 3)"} if no_s1 else {"chosen_step": 250, "eligible_steps": [250], "ctrl_cv": {"pass": True}}, open(run / "cv_select_l3_s1.json", "w"))
    json.dump({"chosen_step": 0, "eligible_steps": [], "ctrl_cv": {"pass": True}}, open(run / "cv_select_l3_red.json", "w"))
    (run / "inputs").mkdir(exist_ok=True)
    json.dump({"chosen": {"trunk_precision": "fp32", "scorer_precision": "fp32", "tf32": "off"}, "calib": "table"}, open(run / "inputs/PRECISION.json", "w"))
    (run / "markers/DONE_S0").write_text("fixture")
    if not no_s1:
        (run / "markers/DONE").write_text("fixture")
    cfg = {"rehearsal": "FIXTURE (20 tokens, tiny REFe, fake planner, harness stand-in): decides nothing", "n_tokens": N_TOK, "n_logs": N_LOG, "tbl": tabs,
           "tbl_sha": [NC.sha256_file(p) for p in tabs], "csv_c1": str(data / "score/refe_stage2_p5c_c1/refe_stage2_p5c_c1.csv").replace("\\", "/"),
           "csv_c1_sha": NC.sha256_file(data / "score/refe_stage2_p5c_c1/refe_stage2_p5c_c1.csv"), "csv_arm": str(data).replace("\\", "/") + "/score/refe_stage2_{name}/refe_stage2_{name}.csv",
           "names": {"s0": "l3_s0", "s1": "l3_s1"}, "run": str(run).replace("\\", "/"), "csv_lines": N_TOK + 2}
    json.dump(cfg, open(root / "config.json", "w"), indent=1)
    return cfg


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build"); b.add_argument("--root", required=True); b.add_argument("--null-cv", action="store_true"); b.add_argument("--no-s1", action="store_true")
    s = sub.add_parser("seam"); s.add_argument("--fx", required=True); s.add_argument("--out", required=True); s.add_argument("--model", action="append", required=True); s.add_argument("--scorer-precision", default="fp32"); s.add_argument("--path-check-every", type=int, default=5); s.add_argument("--tokens", default=None); s.add_argument("--regress", default=None); s.add_argument("--dump-name", default="l3_dump.npz")
    c = sub.add_parser("score"); c.add_argument("--fx", required=True); c.add_argument("--name", required=True); c.add_argument("--data", required=True); c.add_argument("--picks", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "build":
        build(Path(a.root), a.null_cv, a.no_s1)
        print("ZZFX_BUILD_OK", a.root)
        return 0
    if a.cmd == "seam":
        import l3_select as SEL
        out = Path(a.out)
        model = tiny_c1()
        PL = fake_planner_module(model)
        ns = argparse.Namespace(model=a.model, scorer_precision=a.scorer_precision, trunk_precision="fp32", path_check_every=a.path_check_every, dump=str(out / a.dump_name), _regress=a.regress)
        st = SEL.State(ns)
        SEL.install(ns, st, PL)
        only = set(json.load(open(a.tokens))["tokens"]) if a.tokens else None
        run_seam_loop(PL, out, "l3_c1pass", only=only)
        SEL.write_dump(ns, st, {"fixture": "dry_fixture.py"}, 0)
        print("ZZFX_SEAM_OK")
        return 0
    if a.cmd == "score":
        data = Path(a.data)
        pk = np.load(a.picks)
        lab = a.name.split("_")[-1]
        tabs = sorted(str(p) for p in data.glob("full_C1_s*of2.jsonl"))
        write_csv(data / f"score/refe_stage2_{a.name}/refe_stage2_{a.name}.csv", [str(t) for t in pk["token"]], tabs, pk["k_" + lab])
        print("ZZFX_SCORE_OK", a.name)
        return 0


if __name__ == "__main__":
    sys.exit(main())
