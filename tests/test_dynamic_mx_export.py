import importlib.util

import pytest

pytestmark = pytest.mark.skipif(importlib.util.find_spec("torch") is None, reason="PyTorch absent")


def test_pack_codes_layout() -> None:
    import torch

    from calibrated_code_embeddings.dynamic_mx_export import pack_codes

    four = torch.arange(16, dtype=torch.uint8).repeat(2).reshape(1, 1, 32)
    packed_four = pack_codes(four, 4, torch)
    assert packed_four.shape == (1, 4)
    assert int(packed_four[0, 0]) == 0x76543210

    eight = torch.arange(4, dtype=torch.uint8).repeat(8).reshape(1, 1, 32)
    packed_eight = pack_codes(eight, 8, torch)
    assert packed_eight.shape == (1, 8)
    assert int(packed_eight[0, 0]) == 0x03020100
