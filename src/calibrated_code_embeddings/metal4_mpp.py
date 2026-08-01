"""Opt-in Metal 4 MPP execution for the calibrated LFM2.5 FFN payload."""

from __future__ import annotations

from pathlib import Path


class Metal4Int4Ffn:
    """Use the native M=64 primitive and retain the dense BF16 fallback."""

    def __init__(self, feed_forward, packed: dict[str, object], prefix: str) -> None:
        import mlx.core as mx
        import mlx.nn as nn

        if not hasattr(mx.fast, "metal4_int4_ffn"):
            raise RuntimeError(
                "CODE_EMBEDDING_METAL4_INT4 requires an MLX build with "
                "mx.fast.metal4_int4_ffn"
            )
        self.w1 = feed_forward.w1
        self.w2 = feed_forward.w2
        self.w3 = feed_forward.w3
        self.packed_gate = mx.contiguous(packed[f"{prefix}.w1.weight.packed_weight"])
        self.gate_scales = mx.contiguous(packed[f"{prefix}.w1.weight.scales"])
        self.packed_up = mx.contiguous(packed[f"{prefix}.w3.weight.packed_weight"])
        self.up_scales = mx.contiguous(packed[f"{prefix}.w3.weight.scales"])
        self.down_transposed = mx.contiguous(self.w2.weight.T)
        self._native = mx.fast.metal4_int4_ffn
        self._silu = nn.silu
        self._gpu = mx.gpu
        self._bfloat16 = mx.bfloat16
        mx.eval(
            self.packed_gate,
            self.gate_scales,
            self.packed_up,
            self.up_scales,
            self.down_transposed,
        )

    def with_residual(self, values, residual):
        rows = values.size // values.shape[-1]
        if (
            rows == 64
            and values.shape[-1] == 1024
            and values.dtype == self._bfloat16
            and residual.dtype == self._bfloat16
        ):
            return self._native(
                values,
                self.packed_gate,
                self.gate_scales,
                self.packed_up,
                self.up_scales,
                self.down_transposed,
                residual,
                stream=self._gpu,
            )
        activated = self._silu(self.w1(values)) * self.w3(values)
        return residual + self.w2(activated)


def install_metal4_int4_ffns(model, artifact: str | Path) -> int:
    """Install every payload-backed FFN and return the replacement count."""
    import mlx.core as mx

    payload_path = Path(artifact) / "metal_int4.safetensors"
    if not payload_path.exists():
        raise FileNotFoundError(f"missing Metal INT4 payload: {payload_path}")
    packed = dict(mx.load(str(payload_path)))
    installed = 0
    for index, layer in enumerate(model.layers):
        prefix = f"layers.{index}.feed_forward"
        required = (
            f"{prefix}.w1.weight.packed_weight",
            f"{prefix}.w1.weight.scales",
            f"{prefix}.w3.weight.packed_weight",
            f"{prefix}.w3.weight.scales",
        )
        if all(name in packed for name in required):
            layer.feed_forward = Metal4Int4Ffn(layer.feed_forward, packed, prefix)
            installed += 1
    if not installed:
        raise ValueError(f"no payload-backed FFNs found in {payload_path}")
    return installed


class Metal4Int4AttentionLayer:
    """Fixed B=1,L=64 attention+FFN region with the original layer fallback."""

    def __init__(self, layer, packed: dict[str, object], prefix: str) -> None:
        import mlx.core as mx

        if not hasattr(mx.fast, "metal4_int4_attention_layer"):
            raise RuntimeError(
                "CODE_EMBEDDING_METAL4_INT4=layer requires an MLX build with "
                "mx.fast.metal4_int4_attention_layer"
            )
        self.original = layer
        attention = layer.self_attn
        feed_forward = layer.feed_forward
        self.operator_norm = layer.operator_norm.weight
        self.qkv_weight = mx.contiguous(
            mx.concatenate(
                (
                    attention.q_proj.weight,
                    attention.k_proj.weight,
                    attention.v_proj.weight,
                ),
                axis=0,
            ).T
        )
        self.q_norm = attention.q_layernorm.weight
        self.k_norm = attention.k_layernorm.weight
        self.out_weight = mx.contiguous(attention.out_proj.weight.T)
        self.ffn_norm = layer.ffn_norm.weight
        self.packed_gate = mx.contiguous(
            packed[f"{prefix}.feed_forward.w1.weight.packed_weight"]
        )
        self.gate_scales = mx.contiguous(
            packed[f"{prefix}.feed_forward.w1.weight.scales"]
        )
        self.packed_up = mx.contiguous(
            packed[f"{prefix}.feed_forward.w3.weight.packed_weight"]
        )
        self.up_scales = mx.contiguous(
            packed[f"{prefix}.feed_forward.w3.weight.scales"]
        )
        self.down_transposed = mx.contiguous(feed_forward.w2.weight.T)
        self._native = mx.fast.metal4_int4_attention_layer
        self._gpu = mx.gpu
        self._bfloat16 = mx.bfloat16
        mx.eval(
            self.operator_norm,
            self.qkv_weight,
            self.q_norm,
            self.k_norm,
            self.out_weight,
            self.ffn_norm,
            self.packed_gate,
            self.gate_scales,
            self.packed_up,
            self.up_scales,
            self.down_transposed,
        )

    def __call__(self, values, attention_mask=None, token_mask=None):
        import mlx.core as mx

        if (
            values.ndim == 3
            and 1 <= values.shape[0] <= 4
            and values.shape[1:] == (64, 1024)
            and values.dtype == self._bfloat16
            and token_mask is not None
            and token_mask.shape == values.shape[:2]
        ):
            return self._native(
                mx.contiguous(values),
                mx.contiguous(token_mask.reshape(-1)),
                self.operator_norm,
                self.qkv_weight,
                self.q_norm,
                self.k_norm,
                self.out_weight,
                self.ffn_norm,
                self.packed_gate,
                self.gate_scales,
                self.packed_up,
                self.up_scales,
                self.down_transposed,
                stream=self._gpu,
            )
        return self.original(values, attention_mask, token_mask)


def install_metal4_int4_attention_layers(model, artifact: str | Path) -> int:
    """Install fixed-shape whole-layer regions backed by the INT4 payload."""
    import mlx.core as mx

    payload_path = Path(artifact) / "metal_int4.safetensors"
    packed = dict(mx.load(str(payload_path)))
    installed = 0
    for index, layer in enumerate(model.layers):
        prefix = f"layers.{index}"
        required = (
            f"{prefix}.feed_forward.w1.weight.packed_weight",
            f"{prefix}.feed_forward.w1.weight.scales",
            f"{prefix}.feed_forward.w3.weight.packed_weight",
            f"{prefix}.feed_forward.w3.weight.scales",
        )
        if getattr(layer, "is_attention_layer", False) and all(
            name in packed for name in required
        ):
            model.layers[index] = Metal4Int4AttentionLayer(layer, packed, prefix)
            installed += 1
    if not installed:
        raise ValueError(f"no attention-layer payload found in {payload_path}")
    return installed


class _Metal4RegionIdentity:
    def __call__(self, values, attention_mask=None, token_mask=None):
        return values


class _Metal4FinalNormIdentity:
    def __call__(self, values):
        return values


class Metal4Int4Region3:
    """A fixed LFM2.5 layer region executed in one Metal 4 submission."""

    def __init__(
        self,
        layers,
        packed: dict[str, object],
        start: int,
        *,
        quantize_operators: bool = False,
        combine_ffn: bool = False,
        final_norm=None,
    ) -> None:
        import mlx.core as mx

        if not hasattr(mx.fast, "metal4_int4_region3"):
            raise RuntimeError(
                "CODE_EMBEDDING_METAL4_INT4=region3 requires an MLX build with "
                "mx.fast.metal4_int4_region3"
            )
        self.originals = tuple(layers)
        self.final_norm = final_norm
        self.weights = []
        for offset, layer in enumerate(layers):
            index = start + offset
            prefix = f"layers.{index}.feed_forward"
            if layer.is_attention_layer:
                operator = layer.self_attn
                projection = mx.contiguous(
                    mx.concatenate(
                        (
                            operator.q_proj.weight,
                            operator.k_proj.weight,
                            operator.v_proj.weight,
                        ),
                        axis=0,
                    ).T
                )
                auxiliary_1 = operator.q_layernorm.weight
                auxiliary_2 = operator.k_layernorm.weight
                output = mx.contiguous(operator.out_proj.weight.T)
            else:
                operator = layer.conv
                projection = mx.contiguous(operator.in_proj.weight.T)
                auxiliary_1 = mx.contiguous(operator.conv.weight)
                # A fixed eleven-entry layer ABI keeps the native primitive
                # simple; the second auxiliary slot is unused for convolution.
                auxiliary_2 = auxiliary_1
                output = mx.contiguous(operator.out_proj.weight.T)
            gate_packed = mx.contiguous(packed[f"{prefix}.w1.weight.packed_weight"])
            gate_scales = mx.contiguous(packed[f"{prefix}.w1.weight.scales"])
            up_packed = mx.contiguous(packed[f"{prefix}.w3.weight.packed_weight"])
            up_scales = mx.contiguous(packed[f"{prefix}.w3.weight.scales"])
            if combine_ffn:
                import numpy as np

                from .metal_int4 import pack_mpp_int4, symmetric_group_int4

                def unpack_nibbles(value):
                    source = np.asarray(value, dtype=np.uint8)
                    result = np.empty((source.shape[0], source.shape[1] * 2), dtype=np.uint8)
                    result[:, 0::2] = source & 0xF
                    result[:, 1::2] = source >> 4
                    return result

                gate_nibbles = unpack_nibbles(gate_packed)
                up_nibbles = unpack_nibbles(up_packed)
                gate_packed = mx.contiguous(
                    mx.array(gate_nibbles | (up_nibbles << 4))
                )
                gate_scale_values = np.asarray(gate_scales)
                up_scale_values = np.asarray(up_scales)
                interleaved_scales = np.empty(
                    (gate_scale_values.shape[0], gate_scale_values.shape[1] * 2),
                    dtype=np.float16,
                )
                interleaved_scales[:, 0::2] = gate_scale_values
                interleaved_scales[:, 1::2] = up_scale_values
                gate_scales = mx.contiguous(mx.array(interleaved_scales))
            common_tail = (
                layer.ffn_norm.weight,
                gate_packed,
                gate_scales,
                up_packed,
                up_scales,
                mx.contiguous(layer.feed_forward.w2.weight.T),
            )
            if quantize_operators:
                import numpy as np

                from .metal_int4 import pack_mpp_int4, symmetric_group_int4

                def pack_operator(weight):
                    codes, scales, _ = symmetric_group_int4(
                        np.asarray(weight.T.astype(mx.float32)), 1024
                    )
                    return (
                        mx.array(pack_mpp_int4(codes)),
                        mx.array(np.ascontiguousarray(scales.T)),
                    )

                # projection/output are already transposed into the K-major
                # BF16 MPP layout; the packer accepts their original N-by-K form.
                projection_packed, projection_scales = pack_operator(projection)
                output_packed, output_scales = pack_operator(output)
                self.weights.extend(
                    (
                        layer.operator_norm.weight,
                        projection_packed,
                        projection_scales,
                        auxiliary_1,
                        auxiliary_2,
                        output_packed,
                        output_scales,
                        *common_tail,
                    )
                )
            else:
                self.weights.extend(
                    (
                        layer.operator_norm.weight,
                        projection,
                        auxiliary_1,
                        auxiliary_2,
                        output,
                        *common_tail,
                    )
                )
        if final_norm is not None:
            self.weights.append(final_norm.weight)
        self._native = mx.fast.metal4_int4_region3
        self._native_pooled = getattr(mx.fast, "metal4_int4_encoder_pooled", None)
        self._native_tokens = getattr(mx.fast, "metal4_int4_encoder_tokens", None)
        if combine_ffn and final_norm is not None and self._native_pooled is None:
            raise RuntimeError(
                "CODE_EMBEDDING_METAL4_INT4=encoder requires an MLX build with "
                "mx.fast.metal4_int4_encoder_pooled"
            )
        self._gpu = mx.gpu
        self._bfloat16 = mx.bfloat16
        mx.eval(*self.weights)

    def __call__(self, values, attention_mask=None, token_mask=None):
        import mlx.core as mx

        if (
            values.ndim == 3
            and 1 <= values.shape[0] <= 4
            and values.shape[1:] == (64, 1024)
            and values.dtype == self._bfloat16
            and token_mask is not None
            and token_mask.shape == values.shape[:2]
        ):
            return self._native(
                mx.contiguous(values),
                mx.contiguous(token_mask.reshape(-1)),
                self.weights,
                stream=self._gpu,
            )
        for layer in self.originals:
            values = layer(values, attention_mask, token_mask)
        if self.final_norm is not None:
            values = self.final_norm(values)
        return values

    def encode_pooled(self, values, token_mask):
        """Return final normalized embeddings without materializing hidden states."""
        import mlx.core as mx

        if (
            self._native_pooled is None
            or values.ndim != 3
            or not 1 <= values.shape[0] <= 4
            or values.shape[1:] != (64, 1024)
            or values.dtype != self._bfloat16
            or token_mask.shape != values.shape[:2]
        ):
            raise ValueError("pooled Metal 4 encoder requires B=1..4,L=64,H=1024")
        return self._native_pooled(
            mx.contiguous(values),
            mx.contiguous(token_mask.reshape(-1)),
            self.weights,
            stream=self._gpu,
        )

    def encode_token_ids(self, input_ids, token_mask, embedding_weight):
        """Gather embeddings and return normalized vectors in one MTL4 submission."""
        import mlx.core as mx

        if (
            self._native_tokens is None
            or input_ids.ndim != 2
            or not 1 <= input_ids.shape[0] <= 4
            or input_ids.shape[1] != 64
            or input_ids.dtype not in (mx.int32, mx.int64)
            or token_mask.shape != input_ids.shape
            or embedding_weight.ndim != 2
            or embedding_weight.shape[1] != 1024
            or embedding_weight.dtype != self._bfloat16
        ):
            raise ValueError("token-input Metal 4 encoder requires integer B=1..4,L=64")
        return self._native_tokens(
            mx.contiguous(input_ids.astype(mx.int32)),
            mx.contiguous(token_mask.reshape(-1)),
            mx.contiguous(embedding_weight),
            self.weights,
            stream=self._gpu,
        )


def install_metal4_int4_region3(model, artifact: str | Path, start: int = 10) -> int:
    """Replace the fixed attention-convolution-attention span with one region."""
    import mlx.core as mx

    layers = model.layers[start : start + 3]
    if len(layers) != 3 or [layer.is_attention_layer for layer in layers] != [
        True,
        False,
        True,
    ]:
        raise ValueError("Metal 4 region3 requires attention-convolution-attention")
    payload_path = Path(artifact) / "metal_int4.safetensors"
    if not payload_path.exists():
        raise FileNotFoundError(f"missing Metal INT4 payload: {payload_path}")
    packed = dict(mx.load(str(payload_path)))
    for index in range(start, start + 3):
        prefix = f"layers.{index}.feed_forward"
        required = (
            f"{prefix}.w1.weight.packed_weight",
            f"{prefix}.w1.weight.scales",
            f"{prefix}.w3.weight.packed_weight",
            f"{prefix}.w3.weight.scales",
        )
        if not all(name in packed for name in required):
            raise ValueError(f"incomplete Metal INT4 payload for layer {index}")
    model.layers[start] = Metal4Int4Region3(layers, packed, start)
    model.layers[start + 1] = _Metal4RegionIdentity()
    model.layers[start + 2] = _Metal4RegionIdentity()
    return 3


def install_metal4_int4_encoder(
    model, artifact: str | Path, *, quantize_operators: bool = False
) -> int:
    """Replace all 16 LFM2.5 layers with one fixed-shape Metal 4 region."""
    import mlx.core as mx

    layers = model.layers[:]
    expected = [
        False,
        False,
        True,
        False,
        False,
        True,
        False,
        False,
        True,
        False,
        True,
        False,
        True,
        False,
        True,
        False,
    ]
    if len(layers) != 16 or [layer.is_attention_layer for layer in layers] != expected:
        raise ValueError("Metal 4 encoder requires the observed 16-layer LFM2.5 topology")
    payload_path = Path(artifact) / "metal_int4.safetensors"
    if not payload_path.exists():
        raise FileNotFoundError(f"missing Metal INT4 payload: {payload_path}")
    packed = dict(mx.load(str(payload_path)))
    for index in range(16):
        prefix = f"layers.{index}.feed_forward"
        required = (
            f"{prefix}.w1.weight.packed_weight",
            f"{prefix}.w1.weight.scales",
            f"{prefix}.w3.weight.packed_weight",
            f"{prefix}.w3.weight.scales",
        )
        if not all(name in packed for name in required):
            raise ValueError(f"incomplete Metal INT4 payload for layer {index}")
    model.layers[0] = Metal4Int4Region3(
        layers,
        packed,
        0,
        quantize_operators=quantize_operators,
        combine_ffn=True,
        final_norm=model.embedding_norm,
    )
    for index in range(1, 16):
        model.layers[index] = _Metal4RegionIdentity()
    model.embedding_norm = _Metal4FinalNormIdentity()
    return 16
