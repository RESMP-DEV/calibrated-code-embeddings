"""Native MLX body for LiquidAI's bidirectional LFM2.5 encoders."""

from __future__ import annotations

from typing import Any


def build_lfm2_encoder(config: dict[str, Any]):
    """Build the encoder body with non-causal attention and centered short convolutions."""
    import mlx.core as mx
    import mlx.nn as nn
    from mlx_lm.models.lfm2 import MLP, Attention, ModelArgs

    parameters = dict(config)
    parameters.setdefault("block_ff_dim", parameters.get("intermediate_size"))
    args = ModelArgs.from_dict(parameters)

    class BidirectionalShortConv(nn.Module):
        def __init__(self, layer_index: int):
            super().__init__()
            self.layer_index = layer_index
            self.kernel_size = args.conv_L_cache
            self.conv = nn.Conv1d(
                args.hidden_size,
                args.hidden_size,
                self.kernel_size,
                groups=args.hidden_size,
                bias=args.conv_bias,
            )
            self.in_proj = nn.Linear(args.hidden_size, 3 * args.hidden_size, bias=args.conv_bias)
            self.out_proj = nn.Linear(args.hidden_size, args.hidden_size, bias=args.conv_bias)

        def __call__(self, values, mask=None):
            gate, multiplier, projected = mx.split(self.in_proj(values), 3, axis=-1)
            projected = gate * projected
            if mask is not None:
                projected = mx.where(mask[..., None], projected, 0)
            padding = self.kernel_size // 2
            projected = mx.pad(projected, [(0, 0), (padding, padding), (0, 0)])
            convolved = self.conv(projected)[:, : values.shape[1], :]
            return self.out_proj(multiplier * convolved)

    class EncoderLayer(nn.Module):
        def __init__(self, layer_index: int):
            super().__init__()
            self.is_attention_layer = layer_index in args.full_attn_idxs
            if self.is_attention_layer:
                self.self_attn = Attention(args)
            else:
                self.conv = BidirectionalShortConv(layer_index)
            self.feed_forward = MLP(
                dim=args.block_dim,
                ff_dim=args.block_ff_dim,
                multiple_of=args.block_multiple_of,
                auto_adjust_ff_dim=args.block_auto_adjust_ff_dim,
                ffn_dim_multiplier=args.block_ffn_dim_multiplier,
            )
            self.operator_norm = nn.RMSNorm(args.hidden_size, eps=args.norm_eps)
            self.ffn_norm = nn.RMSNorm(args.hidden_size, eps=args.norm_eps)

        def __call__(self, values, attention_mask=None, token_mask=None):
            normalized = self.operator_norm(values)
            if self.is_attention_layer:
                update = self.self_attn(normalized, mask=attention_mask)
            else:
                update = self.conv(normalized, mask=token_mask)
            hidden = values + update
            normalized = self.ffn_norm(hidden)
            if hasattr(self.feed_forward, "with_residual"):
                return self.feed_forward.with_residual(normalized, hidden)
            return hidden + self.feed_forward(normalized)

    class Lfm2EncoderBody(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed_tokens = nn.Embedding(args.vocab_size, args.hidden_size)
            self.layers = [EncoderLayer(index) for index in range(args.num_hidden_layers)]
            self.embedding_norm = nn.RMSNorm(args.hidden_size, eps=args.norm_eps)

        def __call__(self, input_ids, attention_mask=None):
            hidden = self.embed_tokens(input_ids)
            additive_mask = None
            if attention_mask is not None:
                additive_mask = mx.where(
                    attention_mask[:, None, None, :],
                    mx.array(0, dtype=hidden.dtype),
                    mx.array(-1e9, dtype=hidden.dtype),
                )
            for layer in self.layers:
                hidden = layer(hidden, additive_mask, attention_mask)
            return self.embedding_norm(hidden)

    return Lfm2EncoderBody()


def normalize_lfm2_weights(weights: dict[str, Any]) -> dict[str, Any]:
    """Map Transformers encoder checkpoint names and Conv1d layout to MLX."""
    normalized = {}
    for name, value in weights.items():
        if name.startswith("lfm2."):
            name = name.removeprefix("lfm2.")
        elif name.startswith("model.lfm2."):
            name = name.removeprefix("model.lfm2.")
        if name.startswith("lm_head."):
            continue
        if name.endswith("conv.conv.weight") and value.shape[-1] > value.shape[1]:
            value = value.transpose(0, 2, 1)
        normalized[name] = value
    return normalized
