"""The marks of card H-HACT2-21 follow the card's numbers, each side of each border."""
import more_read as M
base = {"PDMS": [0.30, 0.05, 0.5], "NC": [0, -.1, .1], "DAC": [0, -.1, .1], "TTC": [0, -.1, .1], "direction": [0, -.1, .1]}
m = lambda r1=(0, -.2, .2), lost=None, **k: M.marks({**base, **k}, list(r1), lost)[0]
def test_borders():
    assert m() == {"1 CLAIM": True, "2 ADOPT": True}
    assert m(PDMS=[0.249, .05, .5]) == {"1 CLAIM": False, "2 ADOPT": True} and m(PDMS=[0.25, .01, .5])["1 CLAIM"]
    assert m(PDMS=[0.149, .05, .5]) == {"1 CLAIM": False, "2 ADOPT": False} and m(PDMS=[.6, 0.0, 1.2]) == {"1 CLAIM": False, "2 ADOPT": False}
    for k in M.CARE: assert m(**{k: [-.2, -.3, -.01]}) == {"1 CLAIM": True, "2 ADOPT": False}
    assert not m(r1=(-.2, -.3, -.01))["2 ADOPT"] and m(r1=(-.2, -.4, 0))["2 ADOPT"]
    assert m(lost=[])["3 NOTHING LOST"] and not m(lost=["4 ANY CAMERAS"])["3 NOTHING LOST"]
