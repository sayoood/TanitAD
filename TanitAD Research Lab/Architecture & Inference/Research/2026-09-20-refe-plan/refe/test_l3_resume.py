"""CTRL-RESUME (Level 3): uninterrupted N steps == K steps + process exit + resume + N-K steps, BIT-identical, on a tiny real REFe (CPU).  Plus the atomic-write / manifest rules and the MUTATIONS
(optimiser-state restore skipped -> RED; RNG restore skipped -> RED).  The tiny fixture runs the REAL `train_steps` / `save_state` / `latest_complete_state` / `restore_full_state` used by run_train."""
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import numpy as np
import pytest
import torch

import l3_train as T3
import l2_common as C
import l2_controls as K
import l2_train as L2
import tiny3

KW = dict(lr=5e-5, lora_lr=5e-5, warmup=3, weight_decay=0.01, lora_weight_decay=0.0, gamma=2.0, micro_batch=2, grad_ckpt=0)
N, SPLIT, SEED = 6, 3, 0


@pytest.fixture(scope="module")
def world():
    m = tiny3.tiny_model()
    img, props, Y, fold = K.make_fixture(m, 16)
    plan = L2.batch_plan(len(Y), 8, N, SEED)
    return {"m": m, "img": img, "props_t": torch.from_numpy(props), "Y_t": {"s0": torch.from_numpy(Y), "red": torch.from_numpy(L2.red_labels(Y, C.RED_SEED)[0])}, "fold_t": torch.from_numpy(fold), "plan": plan,
            "sha": C.state_sha256(m)}


def new_tr(w, arms=("s0",)):
    return T3.L3Trainer(w["m"], arms, **KW)


def run(w, tr, start, stop, hook=None):
    def get_inputs(idx):
        return w["img"][torch.from_numpy(np.asarray(idx))], None
    Y_t = {a: w["Y_t"][a] for a in tr.arms}
    T3.train_steps(tr, w["plan"], get_inputs, w["props_t"], Y_t, w["fold_t"], start, stop, hook or (lambda u, rec, s: None))


def tensors(x, path=""):
    """flatten any nested state into {path: tensor/np-scalar}"""
    if torch.is_tensor(x):
        yield path, x
    elif isinstance(x, dict):
        for k in sorted(x, key=str):
            yield from tensors(x[k], f"{path}/{k}")
    elif isinstance(x, (list, tuple)):
        for i, v in enumerate(x):
            yield from tensors(v, f"{path}[{i}]")
    elif isinstance(x, (int, float, str, type(None), bool)):
        yield path, torch.tensor(float(x)) if isinstance(x, (int, float)) and not isinstance(x, bool) else torch.tensor(0.0)


def n_diff(a, b):
    A, B = dict(tensors(a)), dict(tensors(b))
    assert set(A) == set(B)
    return sorted(k for k in A if A[k].shape != B[k].shape or not torch.equal(A[k], B[k]))


def model_state(tr):
    return {"members": {k: mb.state() for k, mb in tr.members.items()}, "opt": {k: o.state_dict() for k, o in tr.opts.items()}, "n_updates": dict(tr.n_updates)}


def two_part(w, out, regress=None, perturb_rng=True, arms=("s0",)):
    """K steps -> save_state -> 'process exit' (drop the trainer, trash every RNG) -> fresh trainer built from C1 -> auto-resume from disk -> remaining steps."""
    t1 = new_tr(w, arms)
    run(w, t1, 0, SPLIT)
    T3.save_state(out, SPLIT, t1, "ident", w["sha"])
    rng_at_save = T3.rng_snapshot()
    del t1
    if perturb_rng:                                                     # a new process starts from its own RNG state
        random.seed(12345)
        np.random.seed(777)
        torch.manual_seed(4242)
    t2 = new_tr(w, arms)
    start, blob = T3.latest_complete_state(out, "ident", w["sha"])
    assert start == SPLIT
    assert T3.restore_full_state(t2, blob, regress) == SPLIT
    run(w, t2, SPLIT, N)
    return t2, rng_at_save


def uninterrupted(w, arms=("s0",)):
    t = new_tr(w, arms)
    run(w, t, 0, N)
    return t, T3.rng_snapshot()


def test_ctrl_resume_bit_identical(world, tmp_path):
    ref, ref_rng = uninterrupted(world)
    res, _ = two_part(world, tmp_path / "o")
    assert n_diff(model_state(ref), model_state(res)) == []                                            # EVERY param and EVERY optimiser tensor (exp_avg, exp_avg_sq, step), torch.equal
    assert world["sha"] == C.state_sha256(world["m"])                                                  # the frozen trunk never moved
    assert n_diff(ref_rng["torch"], T3.rng_snapshot()["torch"]) == []                                  # and the RNG stream is where the uninterrupted run left it
    assert len(list(tensors(model_state(ref)))) > 100                                                  # the comparison really covered many tensors


def test_ctrl_resume_two_arms_all_twelve_models(world, tmp_path):
    ref, _ = uninterrupted(world, ("s0", "red"))
    res, _ = two_part(world, tmp_path / "o2", arms=("s0", "red"))
    assert len(ref.keys) == 12 and n_diff(model_state(ref), model_state(res)) == []


def test_mutation_optimizer_state_not_restored_is_red(world, tmp_path):
    ref, _ = uninterrupted(world)
    res, _ = two_part(world, tmp_path / "o3", regress="l3_resume_opt_lost")
    d = n_diff(model_state(ref), model_state(res))
    assert d and any("/opt/" in x or "members" in x for x in d)                                        # Adam moments restarted from zero: parameters AND optimiser differ


def test_mutation_rng_state_not_restored_is_red(world, tmp_path):
    """The data order and the update do not DRAW from the RNG (batch_plan is a pure function of (n, batch, steps, seed); no dropout / sampling in the scorer), so the PARAMETERS stay identical,
    but the saved RNG state is part of the contract and the check is on it directly: with the restore skipped, the resumed process's RNG differs from the uninterrupted run's."""
    ref, ref_rng = uninterrupted(world)
    ok, _ = two_part(world, tmp_path / "o4")
    assert n_diff(ref_rng["torch"], T3.rng_snapshot()["torch"]) == [] and random.getstate() == ref_rng["python"]
    bad, _ = two_part(world, tmp_path / "o5", regress="l3_resume_rng_lost")
    assert n_diff(ref_rng["torch"], T3.rng_snapshot()["torch"]) != []                                  # RED
    assert n_diff(model_state(ref), model_state(bad)) == []                                           # the arithmetic does not depend on it: the stated reason RNG skipping cannot change the params


def test_data_order_is_a_pure_function_of_seed_not_of_rng_or_process():
    random.seed(1)
    a = L2.batch_plan(16, 8, 20, 0)
    torch.manual_seed(99)
    np.random.seed(5)
    b = L2.batch_plan(16, 8, 20, 0)
    assert all((x == y).all() for x, y in zip(a, b))


def test_state_is_atomic_complete_only_with_manifest_and_sha(world, tmp_path):
    out = tmp_path / "o6"
    tr = new_tr(world)
    run(world, tr, 0, 2)
    T3.save_state(out, 2, tr, "ident", world["sha"])
    run(world, tr, 2, 4)
    pt4 = T3.save_state(out, 4, tr, "ident", world["sha"])
    sd = out / "state"
    assert not list(sd.glob("*.tmp"))
    assert T3.latest_complete_state(out, "ident", world["sha"])[0] == 4
    (sd / "state_00004.json").unlink()                                                                 # payload without manifest = NOT complete
    assert T3.latest_complete_state(out, "ident", world["sha"])[0] == 2
    pt4b = T3.save_state(out, 4, tr, "ident", world["sha"])
    raw = bytearray(pt4b.read_bytes())
    raw[len(raw) // 2] ^= 0xFF                                                                         # corrupt payload: sha mismatch -> skipped, older complete state wins
    pt4b.write_bytes(bytes(raw))
    assert T3.latest_complete_state(out, "ident", world["sha"])[0] == 2
    with pytest.raises(SystemExit, match="different argv"):
        T3.latest_complete_state(out, "other", world["sha"])
    with pytest.raises(SystemExit, match="different C1 trunk"):
        T3.latest_complete_state(out, "ident", "0" * 64)
    assert T3.latest_complete_state(tmp_path / "none", "ident", world["sha"]) is None


def test_old_states_pruned_to_two(world, tmp_path):
    out = tmp_path / "o7"
    tr = new_tr(world)
    for s in range(1, 5):
        run(world, tr, s - 1, s)
        T3.save_state(out, s, tr, "i", world["sha"])
    assert sorted(p.name for p in (out / "state").glob("*.json")) == ["state_00003.json", "state_00004.json"]
    assert sorted(p.name for p in (out / "state").glob("*.pt")) == ["state_00003.pt", "state_00004.pt"]


def test_argv_identity_ignores_only_unit_steps():
    a = ["--steps", "2000", "--unit-steps", "80", "--lr", "5e-05"]
    assert T3.argv_identity(a) == T3.argv_identity(["--steps", "2000", "--unit-steps", "40", "--lr", "5e-05"])
    assert T3.argv_identity(a) != T3.argv_identity(["--steps", "2001", "--unit-steps", "80", "--lr", "5e-05"])


def test_run_control_levers():
    c = T3.RunControl(40, 80)
    assert c.stop_for(0, 2000) == 80 and c.stop_for(1920, 2000) == 2000 and c.stop_for(2000, 2000) == 2000
    assert c.state_due(40, 80) and not c.state_due(41, 80) and c.state_due(80, 80)
    assert T3.RunControl(40, 80, "l3_unit_steps_ignored").stop_for(0, 2000) == 2000
    assert T3.RunControl(40, 80, "l3_state_every_ignored").state_every == 0


if __name__ == "__main__":      # G-SUITE runs this file AS A SCRIPT (`python test_l3_resume.py --fast`, l3_gate.SUITE) and needs rc 0 + the token on stdout
    _rc = pytest.main(["-q", "-p", "no:cacheprovider", __file__])
    if _rc == 0:
        print("ZZL3RESUME_PASS")
    sys.exit(int(_rc))
