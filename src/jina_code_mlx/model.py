"""Direct MLX inference for Jina Code Embeddings 1.5B."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from .corpus import PASSAGE_PREFIX, QUERY_PREFIX

InputType = Literal["query", "passage", "raw"]


def prepare_input(text: str, input_type: InputType) -> str:
    if input_type == "query":
        return QUERY_PREFIX + text
    if input_type == "passage":
        return PASSAGE_PREFIX + text
    if input_type == "raw":
        return text
    raise ValueError(f"unsupported input type: {input_type}")


@dataclass(frozen=True)
class EmbeddingBatch:
    vectors: list[list[float]]
    token_count: int


class JinaCodeMLX:
    """Canonical Jina Qwen2 body with last-token pooling and L2 normalization."""

    dimensions = 1536

    def __init__(self, model_path: str | Path) -> None:
        try:
            import mlx.core as mx
            import mlx.nn as nn
            from mlx_lm.models.qwen2 import ModelArgs, Qwen2Model
            from transformers import AutoTokenizer
        except ImportError as error:  # pragma: no cover - exercised in MLX environment
            raise RuntimeError("install the 'mlx' optional dependency") from error

        model_path = Path(model_path)
        self.mx = mx
        self.config = json.loads((model_path / "config.json").read_text())
        self.model = Qwen2Model(ModelArgs.from_dict(self.config))
        weights = mx.load(str(model_path / "model.safetensors"))
        weights = {
            key: value
            for key, value in weights.items()
            if "self_attn.rotary_emb.inv_freq" not in key
        }
        if quantization := self.config.get("quantization"):
            nn.quantize(
                self.model,
                group_size=quantization["group_size"],
                bits=quantization["bits"],
                mode=quantization["mode"],
                class_predicate=lambda path, _module: f"{path}.scales" in weights,
            )
        self.model.load_weights(list(weights.items()), strict=True)
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model.eval()
        if self.config.get("hidden_size") != self.dimensions:
            raise ValueError(
                f"expected {self.dimensions} dimensions, got {self.config.get('hidden_size')}"
            )
        mx.eval(self.model.parameters())

    def encode(
        self,
        texts: Sequence[str],
        *,
        input_type: InputType = "raw",
        truncate: int = 8192,
    ) -> EmbeddingBatch:
        mx = self.mx
        vectors: list[list[float]] = []
        token_count = 0
        for text in texts:
            prepared = prepare_input(text, input_type)
            tokens = self.tokenizer.encode(prepared, add_special_tokens=True)
            if not tokens:
                raise ValueError("cannot embed an empty token sequence")
            tokens = tokens[:truncate]
            hidden = self.model(mx.array([tokens]))
            vector = hidden[0, -1].astype(mx.float32)
            vector = vector / mx.maximum(mx.linalg.norm(vector), 1e-12)
            mx.eval(vector)
            vectors.append(vector.tolist())
            token_count += len(tokens)
        return EmbeddingBatch(vectors=vectors, token_count=token_count)
