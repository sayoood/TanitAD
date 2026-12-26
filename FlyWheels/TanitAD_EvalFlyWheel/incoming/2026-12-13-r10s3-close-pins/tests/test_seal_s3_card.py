"""seal_s3_card.py on the REAL draft card of this tree: both outcomes seal, close_s3_pins.py's own seal check accepts the result, and every refusal fires."""
import hashlib, importlib.util, sys
from pathlib import Path

import pytest

KIT = Path(__file__).resolve().parents[1]; CARD = KIT.parent / "2026-12-11-r10s3-prereg" / "PREREG_R10S3.md"


def load(n):
    s = importlib.util.spec_from_file_location(n, KIT / f"{n}.py"); m = importlib.util.module_from_spec(s); sys.modules[n] = m; s.loader.exec_module(m); return m


S = load("seal_s3_card"); TXT = CARD.read_bytes().decode("utf-8")
pytestmark = pytest.mark.skipif("NOT SEALED" not in TXT.split("\n")[0], reason="the card in this tree is already sealed")
BASE = dict(date="2026-12-15", admitted=("r10bev",), dose={"r10bev": "19"}, outcomes={"r10bev": "LEVER-PASS", "r10wps": "INVALID-DOSE"}, str_md5="1" * 32, hier_md5="2" * 32, xtac="WEAK")


@pytest.mark.parametrize("kw", [{}, dict(admitted=(), dose={}, outcomes={"r10bev": "NULL", "r10wps": "INVALID-DOSE"})])
def test_both_outcomes_seal_and_only_named_lines_change(kw):
    out = S.seal(TXT, **{**BASE, **kw}); a, b = TXT.split("\n"), out.split("\n")
    assert len(a) == len(b) and "SEALED 2026-12-15" in b[0] and "DRAFT" not in b[0]
    ch = [i for i, (x, y) in enumerate(zip(a, b)) if x != y]
    assert len(ch) == 7 and all(a[i].startswith(("# PREREG", "* **Seal", "| **R10S3-")) for i in ch)                 # no bar, rule or estimator line moves
    assert ("**r10bev** (r10bev fixed weight 19)" in out) == (not kw)


def test_the_pins_tool_accepts_the_sealed_card(tmp_path):
    rc = S.main(["--draft", str(CARD), "--out-dir", str(tmp_path), "--date", "2026-12-15", "--admitted", "none", "--read-outcome", "r10bev=NULL", "--read-outcome", "r10wps=NULL", "--str-labels-md5", "1" * 32,
                 "--hier-const-md5", "2" * 32, "--xtac-a1", "WEAK"])
    b = (tmp_path / "PREREG_R10S3.md").read_bytes()
    assert rc == 0 and (tmp_path / "PREREG_R10S3.sha256").read_text().split() == [hashlib.sha256(b).hexdigest(), "PREREG_R10S3.md"] and b"\r" not in b
    C = load("close_s3_pins"); f = [v for k, v in vars(C).items() if callable(v) and "seal" in k.lower() and k != "Refused"]
    assert len(f) == 1 and f[0](tmp_path / "PREREG_R10S3.md")                                                           # the tool's own check, on the real output
    (tmp_path / "PREREG_R10S3.md").write_bytes(b + b" ")
    with pytest.raises(C.Refused): f[0](tmp_path / "PREREG_R10S3.md")                                                   # edited after the seal


@pytest.mark.parametrize("kw,msg", [
    (dict(outcomes={"r10bev": "INVALID-DOSE", "r10wps": "NULL"}), "only PASS"), (dict(outcomes={"r10bev": "PASS"}), "r10wps"), (dict(dose={}), "--dose"), (dict(str_md5="x"), "md5"), (dict(date="today"), "date"),
    (dict(xtac="ADVERSE"), "Q9"), (dict(xtac=""), "Q9"), (dict(admitted=(), dose={}), "not admitted"), (dict(admitted=(), outcomes={"r10bev": "NULL", "r10wps": "NULL"}), "not admitted")])
def test_RED_every_refusal_fires(kw, msg):
    with pytest.raises(S.Refused, match=msg): S.seal(TXT, **{**BASE, **kw})


def test_the_read_kit_gets_the_cards_sha_once(tmp_path):
    src = (KIT.parent / "2026-12-07-r10-arm-read" / "code" / "r10_s3.py").read_bytes(); k = tmp_path / "r10_s3.py"; k.write_bytes(src)
    a = ["--draft", str(CARD), "--date", "2026-12-15", "--admitted", "none", "--read-outcome", "r10bev=NULL", "--read-outcome", "r10wps=NULL", "--str-labels-md5", "1" * 32, "--hier-const-md5", "2" * 32, "--read-kit", str(k)]
    assert S.main(a + ["--out-dir", str(tmp_path / "o"), "--xtac-a1", "WEAK"]) == 0
    sha = hashlib.sha256((tmp_path / "o" / "PREREG_R10S3.md").read_bytes()).hexdigest(); out = k.read_bytes()
    assert f'CARD_SEALED_SHA256 = "{sha}"\n'.encode() in out and b"SEALED 2026-12-15" in out and out.count(b"\n") == src.count(b"\n"); compile(out, "r10_s3.py", "exec")
    assert len([1 for x, y in zip(src.split(b"\n"), out.split(b"\n")) if x != y]) == 2
    assert S.main(a + ["--out-dir", str(tmp_path / "o"), "--xtac-a1", "WEAK"]) == 0 and k.read_bytes() == out                  # same card: no-op
    assert S.main(a + ["--out-dir", str(tmp_path / "p"), "--xtac-a1", "OTHER"]) == 2 and not (tmp_path / "p").exists() and k.read_bytes() == out   # another card: refused, nothing written


def test_RED_a_leftover_proposal_refuses():
    with pytest.raises(S.Refused, match="PROPOSED"): S.seal(TXT.replace("**Operational reading.**", "**Operational reading.** PROPOSED:"), **BASE)


def test_the_stop_rule_text_matches_the_outcome_code():
    sec = TXT[TXT.index("### 2.3"):TXT.index("### 2.4")]
    assert "EITHER inference seed" not in sec and sec.count("at BOTH inference seeds") >= 2                              # sec. 9 item 1 and r10_s3_outcome.py: both
