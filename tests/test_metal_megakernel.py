import importlib.util
from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.skipif(importlib.util.find_spec("mlx") is None, reason="MLX absent")


def test_megakernel_constants_match_lfm_230m() -> None:
    from calibrated_code_embeddings.metal_megakernel import (
        GROUP_SIZE,
        HIDDEN_SIZE,
        INTERMEDIATE_SIZE,
        TOKENS_PER_THREADGROUP,
    )

    assert (HIDDEN_SIZE, INTERMEDIATE_SIZE, GROUP_SIZE) == (1024, 2560, 32)
    assert TOKENS_PER_THREADGROUP * INTERMEDIATE_SIZE * 2 <= 32 * 1024


def _quantized_layer(shape: tuple[int, int], *, mode: str = "mxfp4") -> SimpleNamespace:
    return SimpleNamespace(
        mode=mode,
        bits=4,
        group_size=32,
        weight=SimpleNamespace(shape=shape),
    )


def test_megakernel_accepts_only_the_calibrated_230m_layout() -> None:
    from calibrated_code_embeddings.metal_megakernel import Mxfp4FfnMegakernel

    feed_forward = SimpleNamespace(
        w1=_quantized_layer((2560, 128)),
        w2=_quantized_layer((1024, 320)),
        w3=_quantized_layer((2560, 128)),
    )
    wrapped = Mxfp4FfnMegakernel(feed_forward)

    assert (wrapped.w1, wrapped.w2, wrapped.w3) == (
        feed_forward.w1,
        feed_forward.w2,
        feed_forward.w3,
    )


@pytest.mark.parametrize(
    ("layer", "replacement"),
    [
        ("w1", _quantized_layer((2560, 128), mode="affine")),
        ("w2", _quantized_layer((1024, 319))),
        ("w3", _quantized_layer((2559, 128))),
    ],
)
def test_megakernel_rejects_incompatible_quantization(layer: str, replacement) -> None:
    from calibrated_code_embeddings.metal_megakernel import Mxfp4FfnMegakernel

    feed_forward = SimpleNamespace(
        w1=_quantized_layer((2560, 128)),
        w2=_quantized_layer((1024, 320)),
        w3=_quantized_layer((2560, 128)),
    )
    setattr(feed_forward, layer, replacement)

    with pytest.raises(ValueError):
        Mxfp4FfnMegakernel(feed_forward)


def test_stacked_ffn_requires_matching_gate_and_up_modes() -> None:
    from calibrated_code_embeddings.metal_megakernel import MxfpStackedFfn

    feed_forward = SimpleNamespace(
        w1=_quantized_layer((2560, 128)),
        w2=_quantized_layer((1024, 320)),
        w3=_quantized_layer((2560, 256), mode="mxfp8"),
    )
    with pytest.raises(ValueError, match="matching native MX"):
        MxfpStackedFfn(feed_forward)


def test_native_dual_accepts_mixed_mxfp4_mxfp8_modes() -> None:
    from calibrated_code_embeddings.metal_megakernel import MxfpNativeDualFfn

    feed_forward = SimpleNamespace(
        w1=_quantized_layer((2560, 128)),
        w2=_quantized_layer((1024, 320)),
        w3=SimpleNamespace(
            mode="mxfp8",
            bits=8,
            group_size=32,
            weight=SimpleNamespace(shape=(2560, 256)),
        ),
    )

    wrapped = MxfpNativeDualFfn(feed_forward)
    assert (wrapped.w1, wrapped.w3) == (feed_forward.w1, feed_forward.w3)


def test_native_residual_accepts_mxfp8_down_projection(monkeypatch) -> None:
    import mlx.core as mx

    from calibrated_code_embeddings.metal_megakernel import MxfpNativeResidualFfn

    monkeypatch.setenv("CODE_EMBEDDING_RESIDUAL_MIN_ROWS", "768")
    monkeypatch.setattr(
        mx.fast,
        "quantized_matmul_residual",
        lambda *args, **kwargs: None,
        raising=False,
    )
    feed_forward = SimpleNamespace(
        w1=_quantized_layer((2560, 128)),
        w2=SimpleNamespace(mode="mxfp8", bits=8, group_size=32),
        w3=_quantized_layer((2560, 128)),
    )

    wrapped = MxfpNativeResidualFfn(feed_forward)
    assert wrapped.w2 is feed_forward.w2
    assert wrapped.minimum_rows == 768
