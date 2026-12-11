"""Shared fixture: torch's TF32 flags are PROCESS-GLOBAL, and the Level 2 entry points now set them (AMENDMENT 2).  Every test starts from the torch defaults and leaves them as it found them."""
import pytest
import torch


@pytest.fixture(autouse=True)
def _restore_tf32_flags():
    before = (torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32)
    torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32 = True, False        # the torch defaults: so `off` is always a CHANGE a test can see
    yield
    torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32 = before
