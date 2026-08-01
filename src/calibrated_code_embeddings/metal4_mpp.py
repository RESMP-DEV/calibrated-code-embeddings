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
