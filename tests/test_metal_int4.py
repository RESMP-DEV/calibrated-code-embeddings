import numpy as np
import pytest

from calibrated_code_embeddings.metal_int4 import (
    is_metal_int4_projection,
    pack_mpp_int4,
    projection_layer_index,
    symmetric_group_int4,
)


def test_selects_only_fused_gate_up_projections() -> None:
    assert is_metal_int4_projection("layers.3.feed_forward.w1.weight")
    assert is_metal_int4_projection("layers.3.feed_forward.w3.weight")
    assert not is_metal_int4_projection("layers.3.feed_forward.w2.weight")
    assert not is_metal_int4_projection("layers.3.attention.q_proj.weight")
    assert projection_layer_index("layers.13.feed_forward.w3.weight") == 13
    assert projection_layer_index("layers.13.feed_forward.w2.weight") is None


def test_symmetric_group_int4_uses_shared_signed_scale() -> None:
    weight = np.asarray([[0.0, 1.0, -2.0, 7.0, -7.0, 3.4, -3.6, 0.0]], dtype=np.float32)
    codes, scales, restored = symmetric_group_int4(weight, group_size=4)

    assert codes.tolist() == [[0, 1, -2, 7, -7, 3, -4, 0]]
    assert scales.shape == (1, 2)
    assert restored.shape == weight.shape
    assert np.allclose(restored[0, :4], [0, 1, -2, 7], atol=0.01)


def test_zero_group_is_stable() -> None:
    codes, scales, restored = symmetric_group_int4(np.zeros((2, 4)), group_size=4)
    assert not np.any(codes)
    assert not np.any(scales)
    assert not np.any(restored)


def test_mpp_pack_is_k_major_twos_complement() -> None:
    codes = np.asarray([[1, -1], [-7, 7], [2, -2], [-3, 3]], dtype=np.int8)
    packed = pack_mpp_int4(codes)

    assert packed.shape == (2, 2)
    assert packed.tolist() == [[0x91, 0xD2], [0x7F, 0x3E]]


def test_rejects_non_divisible_groups_and_odd_output_width() -> None:
    with pytest.raises(ValueError, match="not divisible"):
        symmetric_group_int4(np.zeros((2, 5)), group_size=4)
    with pytest.raises(ValueError, match="even output width"):
        pack_mpp_int4(np.zeros((3, 4), dtype=np.int8))
