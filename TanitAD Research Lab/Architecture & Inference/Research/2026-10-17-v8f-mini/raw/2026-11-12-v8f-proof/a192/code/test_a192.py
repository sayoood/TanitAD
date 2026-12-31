import ast, pathlib, numpy as np
src = pathlib.Path(__file__).with_name("read_a192.py").read_text(encoding="utf-8"); ns = {"np": np, "B": 2000}
exec(compile(ast.Module([n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name in ("name_of", "two_level", "point")], []), "x", "exec"), ns)
name_of, two_level = ns["name_of"], ns["two_level"]
C = lambda D, lo, hi: dict(D=D, lo=lo, hi=hi)
ev = {k: C(-.1, -.3, .1) for k in "abcde"}; i0 = {"x": C(0, -.1, .1), "y": C(0, -.1, .1)}


def test_names():
    assert name_of(False, ev, i0) == "CONDREAD-INVALID"
    assert name_of(True, {**ev, "a": C(.2, .1, .3)}, {"x": C(-1, -2, -.5)}) == "CONDREAD-REVERSES"
    assert name_of(True, ev, {**i0, "x": C(-.2, -.3, -.1)}) == "CONDREAD-GROWS"
    assert name_of(True, ev, {**i0, "y": C(.2, .1, .3)}) == "CONDREAD-SHRINKS"
    assert name_of(True, ev, i0) == "CONDREAD-EVEN"
    assert name_of(True, {**ev, "b": C(.05, -.1, .2)}, i0) == "CONDREAD-MIXED"


def test_two_level_finds_a_planted_interaction_and_shrinks_with_seeds():
    g = np.random.default_rng(0); m = np.arange(141) < 49; c = np.full((6, 141), 17.); d = g.normal(0, .3, (6, 141)) + g.normal(0, .1, (6, 1)) + np.where(m, -.5, 0); s = d * c
    e = two_level(s, c, [m, ~m], 6); x = e[:, 0] - e[:, 1]; assert np.percentile(x, 97.5) < 0 and abs(x.mean() + .5) < .1
    assert two_level(s, c, [m], 2).std() > two_level(s, c, [m], 6).std()
