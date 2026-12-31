"""MM 2026-12-06: deliberate-regression arm for the rewritten test_p3_wpi_reach::test_8. The mutant cuts WP-B's address out of the agent
cross-attention (`CrossAttnLayer._agent_bias` returns None, so no knockout can move the decoder state); the test MUST then FAIL.
Run from <tree>/stack with PYTHONPATH = <pyt>:<tree>/stack:<tree>/stack/scripts. Prints MUTANT-RED (good) or MUTANT-SURVIVED (bad)."""
import sys

import pytest

from tanitad.refs import refc

refc.CrossAttnLayer._agent_bias = lambda self, agent_index, pad: None
rc = pytest.main(["-q", "-p", "no:cacheprovider", "--basetemp=" + sys.argv[1], "tests/test_p3_wpi_reach.py", "-k", "test_8"])
print("MUTANT-RED" if rc != 0 else "MUTANT-SURVIVED", "rc", int(rc))
