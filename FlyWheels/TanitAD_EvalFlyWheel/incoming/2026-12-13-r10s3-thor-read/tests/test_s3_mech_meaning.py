"""MM 2026-12-13: what the S3 mechanism check MEANS (PREREG_XTAC Amendment 4), pinned on the runner's own lines. The rebuild test only says a derived file was not edited by hand; these say that the
arms, their donor, the oracle goal and the C1-THOR replicate are the sealed ones. Each was seen RED under its own break before landing (MM_VERIFY.md)."""
import os
import re

import pytest

import conftest as C

T = open(os.path.join(C.KIT, "thor", "thor_s3_mech.sh"), encoding="utf-8").read()
LIVE = [ln.strip() for ln in T.splitlines() if ln.strip() and not ln.strip().startswith("#")]


def one(pat):
    m = [ln for ln in LIVE if re.search(pat, ln)]
    assert len(m) == 1, (pat, m)
    return m[0]


def test_every_roll_and_the_reader_run_in_the_s3_mode():
    assert " --xtac-arm $ARM --s3-tgp " in one(r"tac_probe\.py \$P/code")
    assert "xtac_read.py read --s3-tgp " in one(r"xtac_read\.py read ")


def test_the_oracle_goal_is_built_into_the_ground_truth():
    assert "--goal4" in one(r"build_xtac_gt\.py --inputs").split()


@pytest.mark.parametrize("arm,tag,tail", [("OWN", "OWN", "$SAMPLE --gt $GT"), ("OWN", "OWNREP", "$SAMPLE --gt $GT"), ("K-SHUF", "K-SHUF", "$SAMPLE --gt $GT --donor $OWNB"),
                                          ("O-TGP4", "O-TGP4", "$SAMPLE --gt $GT"), ("SELF", "SELF", "$TSELF")])
def test_each_full_roll_is_the_sealed_arm_on_the_sealed_tokens(arm, tag, tail):
    assert one(rf"^roll {re.escape(arm)} {re.escape(tag)} ").split("#")[0].strip() == f"roll {arm} {tag} {tail}"


def test_the_donor_is_the_OWN_roll_and_no_other_arm_is_rolled():
    assert one(r"^OWNB=") == "OWNB=$XTD/roll_OWN/bridge"
    assert sorted(ln.split()[1] + ":" + ln.split()[2] for ln in LIVE if re.match(r"roll [A-Z]", ln)) == sorted(
        ["OWN:smokeown", "SELF:smokeself", "OWN:smokeowd1", "OWN:OWN", "OWN:OWNREP", "K-SHUF:K-SHUF", "O-TGP4:O-TGP4", "SELF:SELF"])   # K-CUT, O-SHARP, O-HYP, O-GOAL2, O-ALL: not in S3


def test_c1_thor_compares_OWN_with_its_REPLICATE_never_with_itself():
    ln = one(r"--harness-s0 ")
    assert re.findall(r"--harness-s([01]) \$SCD/scores/(\S+)/(\S+)\.csv", ln) == [("0", "r8sel_xtOWNREP_R8_LEGAL", "r8sel_xtOWNREP_R8_LEGAL"), ("1", "r8sel_xtOWNREP_R8_LEGAL_s1", "r8sel_xtOWNREP_R8_LEGAL_s1")]
    assert one(r"^for A in OWN ") == "for A in OWN OWNREP K-SHUF O-TGP4; do"                                # every compared arm is scored
