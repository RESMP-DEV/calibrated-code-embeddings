"""Direct native MLX inference for supported code embedding models."""

from __future__ import annotations

import json
import os
from collections import defaultdict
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
        vectors: list[list[float] | None] = [None] * len(texts)
        buckets: dict[int, list[tuple[int, list[int]]]] = defaultdict(list)
        token_count = 0
        for index, text in enumerate(texts):
            tokens = self.tokenizer.encode(
                prepare_input(text, input_type), add_special_tokens=True
            )[:truncate]
            if not tokens:
                raise ValueError("cannot embed an empty token sequence")
            buckets[len(tokens)].append((index, tokens))
            token_count += len(tokens)

        # Qwen2 has no padding-mask argument. Grouping exact token lengths keeps
        # last-token pooling identical to the canonical one-sequence path.
        for length, bucket in buckets.items():
            batch_size = 2 if length > 1024 else 4 if length > 512 else 16
            for start in range(0, len(bucket), batch_size):
                batch = bucket[start : start + batch_size]
                hidden = self.model(mx.array([tokens for _, tokens in batch]))
                pooled = hidden[:, -1].astype(mx.float32)
                pooled = pooled / mx.maximum(
                    mx.linalg.norm(pooled, axis=-1, keepdims=True), 1e-12
                )
                mx.eval(pooled)
                for (index, _tokens), vector in zip(batch, pooled.tolist(), strict=True):
                    vectors[index] = vector

        if any(vector is None for vector in vectors):
            raise RuntimeError("embedding batch was not fully populated")
        return EmbeddingBatch(
            vectors=[vector for vector in vectors if vector is not None],
            token_count=token_count,
        )


class Lfm2CodeMLX:
    """Bidirectional LFM2.5 encoder with masked mean pooling and normalization."""

    def __init__(self, model_path: str | Path) -> None:
        try:
            import mlx.core as mx
            import mlx.nn as nn
            from transformers import AutoTokenizer
        except ImportError as error:  # pragma: no cover
            raise RuntimeError("install the 'mlx' optional dependency") from error

        from .lfm2_encoder import build_lfm2_encoder, normalize_lfm2_weights

        model_path = Path(model_path)
        self.mx = mx
        self.config = json.loads((model_path / "config.json").read_text())
        embedding_config_path = model_path / "embedding_config.json"
        self.embedding_config = (
            json.loads(embedding_config_path.read_text())
            if embedding_config_path.exists()
            else {"query_prefix": "query: ", "passage_prefix": "passage: "}
        )
        self.dimensions = int(self.config["hidden_size"])
        self.model = build_lfm2_encoder(self.config)
        weights = normalize_lfm2_weights(dict(mx.load(str(model_path / "model.safetensors"))))
        if quantization := self.config.get("quantization"):
            high_precision = quantization.get("high_precision", {})
            high_layers = set(high_precision.get("layers", ()))

            def quantize_layer(path, _module):
                if f"{path}.scales" not in weights:
                    return False
                if path in high_layers:
                    return {
                        "group_size": high_precision["group_size"],
                        "bits": high_precision["bits"],
                        "mode": high_precision["mode"],
                    }
                return True

            nn.quantize(
                self.model,
                group_size=quantization["group_size"],
                bits=quantization["bits"],
                mode=quantization["mode"],
                class_predicate=quantize_layer,
            )
        self.model.load_weights(list(weights.items()), strict=True)
        qmm_dtype_name = os.environ.get("CODE_EMBEDDING_QMM_DTYPE")
        if qmm_dtype_name:
            if not quantization:
                raise ValueError(
                    "CODE_EMBEDDING_QMM_DTYPE requires a quantized model artifact"
                )
            if qmm_dtype_name not in {"bfloat16", "float16"}:
                raise ValueError(
                    "CODE_EMBEDDING_QMM_DTYPE must be bfloat16 or float16"
                )
            self.model.set_dtype(getattr(mx, qmm_dtype_name))
        self.megakernel_layers = 0
        self.dense_cache_layers = 0
        self.metal4_int4_layers = 0
        megakernel_mode = os.environ.get("CODE_EMBEDDING_MEGAKERNEL")
        dense_cache_mode = os.environ.get("CODE_EMBEDDING_DENSE_CACHE")
        metal4_int4_mode = os.environ.get("CODE_EMBEDDING_METAL4_INT4")
        self.metal4_int4_mode = metal4_int4_mode
        if sum(bool(mode) for mode in (megakernel_mode, dense_cache_mode, metal4_int4_mode)) > 1:
            raise ValueError(
                "CODE_EMBEDDING_MEGAKERNEL, CODE_EMBEDDING_DENSE_CACHE, and "
                "CODE_EMBEDDING_METAL4_INT4 are mutually exclusive"
            )
        if metal4_int4_mode:
            if metal4_int4_mode == "encoder":
                from .metal4_mpp import install_metal4_int4_encoder

                self.metal4_int4_layers = install_metal4_int4_encoder(
                    self.model, model_path
                )
            elif metal4_int4_mode == "layer":
                from .metal4_mpp import install_metal4_int4_attention_layers

                self.metal4_int4_layers = install_metal4_int4_attention_layers(
                    self.model, model_path
                )
            elif metal4_int4_mode in {"1", "ffn"}:
                from .metal4_mpp import install_metal4_int4_ffns

                self.metal4_int4_layers = install_metal4_int4_ffns(
                    self.model, model_path
                )
            else:
                raise ValueError(
                    "CODE_EMBEDDING_METAL4_INT4 must be one of encoder, layer, "
                    "ffn, or 1"
                )
        if dense_cache_mode:
            from .metal_dense_cache import install_calibrated_dense_cache

            self.dense_cache_layers = install_calibrated_dense_cache(
                self.model, dtype_name=dense_cache_mode
            )
        if megakernel_mode == "stacked":
            from .metal_megakernel import install_lfm2_stacked_mx_ffns

            self.megakernel_layers = install_lfm2_stacked_mx_ffns(self.model)
        elif megakernel_mode == "native-dual":
            from .metal_megakernel import install_lfm2_native_dual_mx_ffns

            self.megakernel_layers = install_lfm2_native_dual_mx_ffns(self.model)
        elif megakernel_mode == "native-residual":
            from .metal_megakernel import install_lfm2_native_residual_mx_ffns

            self.megakernel_layers = install_lfm2_native_residual_mx_ffns(self.model)
        elif megakernel_mode in {"1", "fused", "full"}:
            from .metal_megakernel import install_lfm2_mxfp4_megakernels

            self.megakernel_layers = install_lfm2_mxfp4_megakernels(
                self.model, full=megakernel_mode == "full"
            )
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        self.model.eval()
        mx.eval(self.model.parameters())

    def _prepare(self, text: str, input_type: InputType) -> str:
        if input_type == "query":
            return str(self.embedding_config["query_prefix"]) + text
        if input_type == "passage":
            return str(self.embedding_config["passage_prefix"]) + text
        if input_type == "raw":
            return text
        raise ValueError(f"unsupported input type: {input_type}")

    def encode(
        self,
        texts: Sequence[str],
        *,
        input_type: InputType = "raw",
        truncate: int = 8192,
    ) -> EmbeddingBatch:
        mx = self.mx
        vectors: list[list[float] | None] = [None] * len(texts)
        token_count = 0
        prepared = [self._prepare(text, input_type) for text in texts]
        order = sorted(range(len(prepared)), key=lambda index: len(prepared[index]))
        start = 0
        while start < len(order):
            length = len(prepared[order[start]])
            batch_size = 1 if length > 2000 else 2 if length > 1000 else 4 if length > 500 else 16
            if self.metal4_int4_mode == "encoder":
                batch_size = min(batch_size, 4)
            indices = order[start : start + batch_size]
            start += len(indices)
            batch_texts = [prepared[index] for index in indices]
            encoded = self.tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=truncate,
                return_tensors="np",
            )
            if (
                self.metal4_int4_mode == "encoder"
                and encoded["input_ids"].shape[1] <= 64
            ):
                encoded = self.tokenizer(
                    batch_texts,
                    padding="max_length",
                    truncation=True,
                    max_length=64,
                    return_tensors="np",
                )
            input_ids = mx.array(encoded["input_ids"])
            mask = mx.array(encoded["attention_mask"]).astype(mx.bool_)
            native_region = self.model.layers[0]
            if (
                self.metal4_int4_mode == "encoder"
                and input_ids.shape[0] <= 4
                and input_ids.shape[1] == 64
                and hasattr(native_region, "encode_pooled")
            ):
                embedded = self.model.embed_tokens(input_ids)
                pooled = native_region.encode_pooled(embedded, mask)
            else:
                hidden = self.model(input_ids, attention_mask=mask).astype(mx.float32)
                float_mask = mask[..., None].astype(mx.float32)
                pooled = mx.sum(hidden * float_mask, axis=1) / mx.maximum(
                    mx.sum(float_mask, axis=1), 1
                )
                pooled = pooled / mx.maximum(
                    mx.linalg.norm(pooled, axis=-1, keepdims=True), 1e-12
                )
            mx.eval(pooled)
            for index, vector in zip(indices, pooled.tolist(), strict=True):
                vectors[index] = vector
            token_count += int(mx.sum(mask).item())
        if any(vector is None for vector in vectors):
            raise RuntimeError("embedding batch was not fully populated")
        return EmbeddingBatch(
            vectors=[vector for vector in vectors if vector is not None],
            token_count=token_count,
        )


def load_mlx_embedding_model(model_path: str | Path):
    """Load a supported artifact based on its configuration."""
    path = Path(model_path)
    config = json.loads((path / "config.json").read_text())
    if config.get("model_type") == "lfm2":
        return Lfm2CodeMLX(path)
    if config.get("model_type") == "qwen2":
        return JinaCodeMLX(path)
    raise ValueError(f"unsupported model_type: {config.get('model_type')}")
