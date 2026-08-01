"""Export a private fixed-shape Core ML W8A8 LFM2.5 embedding model."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np


def torchscript_layer_index(module_path: list[str]) -> int | None:
    if not module_path or module_path[0] != "backbone":
        return None
    candidates = module_path[1:3]
    for candidate in candidates:
        if candidate.isdigit():
            return int(candidate)
    return None


def _read_calibration(path: Path, limit: int) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    with path.open() as handle:
        for line in handle:
            rows.append(json.loads(line))
            if len(rows) >= limit:
                break
    if not rows:
        raise ValueError("calibration corpus is empty")
    return rows


def _encode_fixed(tokenizer, text: str, prefix: str, sequence_length: int) -> dict[str, np.ndarray]:
    encoded = tokenizer(
        prefix + text,
        max_length=sequence_length,
        padding="max_length",
        truncation=True,
        return_tensors="np",
    )
    return {
        "input_ids": encoded["input_ids"].astype(np.int32),
        "attention_mask": encoded["attention_mask"].astype(np.int32),
    }


def export_shape(
    model_path: Path,
    corpus_path: Path,
    output_path: Path,
    *,
    input_type: str,
    sequence_length: int,
    calibration_samples: int,
    precision_mode: str,
    float_only: bool,
) -> dict[str, object]:
    import coremltools as ct
    import torch
    from coremltools.optimize import _utils as optimize_utils
    from coremltools.optimize import coreml
    from transformers import AutoModel, AutoTokenizer
    from transformers.models.lfm2 import modeling_lfm2

    class EmbeddingWrapper(torch.nn.Module):
        def __init__(self, backbone: torch.nn.Module) -> None:
            super().__init__()
            self.backbone = backbone

        def forward(self, input_ids, attention_mask):
            hidden = self.backbone(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=False,
                return_dict=False,
            )[0]
            mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1)
            # Keep final L2 normalization in the host runtime so quantization
            # targets the encoder's expensive conv/linear blocks only.
            return pooled.float()

    embedding_config = json.loads((model_path / "embedding_config.json").read_text())
    prefix = str(embedding_config[f"{input_type}_prefix"])
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    backbone = AutoModel.from_pretrained(
        model_path,
        trust_remote_code=True,
        attn_implementation="eager",
        dtype=torch.float32,
    ).eval()

    # The upstream implementation constructs shapes through tensor-to-Python
    # integer casts. They are equivalent for this cache-free fixed-shape encoder,
    # but Core ML cannot lower those dynamic casts. Keep the math and express the
    # mask/rotary/GQA operations with directly traceable tensor operations.
    def coreml_bidirectional_mask(
        config,
        input_embeds=None,
        attention_mask=None,
        **kwargs,
    ):
        del config
        if input_embeds is None:
            input_embeds = kwargs["inputs_embeds"]
        if attention_mask is None:
            return None
        return (attention_mask == 0).to(input_embeds.dtype)[:, None, None, :] * -1e4

    def coreml_rotate_half(value):
        head_dim = int(
            getattr(
                backbone.config,
                "head_dim",
                backbone.config.hidden_size // backbone.config.num_attention_heads,
            )
        )
        midpoint = head_dim // 2
        return torch.cat((-value[..., midpoint:], value[..., :midpoint]), dim=-1)

    def coreml_repeat_kv(hidden_states, repeats):
        return hidden_states.repeat_interleave(repeats, dim=1)

    modeling_lfm2.create_causal_mask = coreml_bidirectional_mask
    modeling_lfm2.rotate_half = coreml_rotate_half
    modeling_lfm2.repeat_kv = coreml_repeat_kv
    wrapper = EmbeddingWrapper(backbone).eval()
    sample = _encode_fixed(tokenizer, "fixed shape trace sample", prefix, sequence_length)
    example = tuple(torch.from_numpy(sample[name]) for name in ("input_ids", "attention_mask"))

    started = time.perf_counter()
    with torch.inference_mode():
        traced = torch.jit.trace(wrapper, example, strict=False)
        reference = traced(*example).numpy()
    trace_seconds = time.perf_counter() - started

    if precision_mode == "float32":
        compute_precision = ct.precision.FLOAT32
    elif precision_mode == "float16":
        compute_precision = ct.precision.FLOAT16
    elif precision_mode == "hybrid-conv-fp32":
        # Preserve convolution arithmetic while probing whether the rest of
        # the backbone can be lowered to an ANE-friendly FP16 graph.
        def lower_non_conv(op):
            return op.op_type != "conv"

        compute_precision = ct.transform.FP16ComputePrecision(
            op_selector=lower_non_conv
        )
    elif precision_mode == "hybrid-late-fp32":
        def lower_early_layers(op):
            module_path = []
            for source, names in op.scopes.items():
                if source.name == "TORCHSCRIPT_MODULE_NAME":
                    module_path = names
                    break
            is_late_backbone = torchscript_layer_index(module_path) in {11, 12, 13}
            return not is_late_backbone

        compute_precision = ct.transform.FP16ComputePrecision(
            op_selector=lower_early_layers
        )
    else:
        raise ValueError(f"unsupported precision mode: {precision_mode}")

    started = time.perf_counter()
    float_model = ct.convert(
        traced,
        convert_to="mlprogram",
        inputs=[
            ct.TensorType(name="input_ids", shape=(1, sequence_length), dtype=np.int32),
            ct.TensorType(name="attention_mask", shape=(1, sequence_length), dtype=np.int32),
        ],
        outputs=[ct.TensorType(name="embedding")],
        minimum_deployment_target=ct.target.iOS18,
        compute_precision=compute_precision,
    )
    convert_seconds = time.perf_counter() - started
    float_path = output_path.with_name(output_path.stem + f"-{precision_mode}.mlpackage")
    float_path.parent.mkdir(parents=True, exist_ok=True)
    float_model.save(float_path)

    float_cpu_model = ct.models.MLModel(str(float_path), compute_units=ct.ComputeUnit.CPU_ONLY)
    float_prediction = float_cpu_model.predict(sample)["embedding"]
    reference_norm = float(np.linalg.norm(reference))
    float_prediction_norm = float(np.linalg.norm(float_prediction))
    float_cosine = None
    if reference_norm > 0 and float_prediction_norm > 0:
        float_cosine = float(
            np.sum(reference * float_prediction) / (reference_norm * float_prediction_norm)
        )
    if float_only:
        report = {
            "model": str(model_path),
            "artifact": str(float_path),
            "visibility": "private-local-only",
            "precision_mode": precision_mode,
            "input_type": input_type,
            "sequence_length": sequence_length,
            "trace_seconds": trace_seconds,
            "convert_seconds": convert_seconds,
            "trace_vs_coreml_cosine": float_cosine,
            "trace_embedding_norm": reference_norm,
            "coreml_embedding_norm": float_prediction_norm,
            "artifact_bytes": sum(
                path.stat().st_size for path in float_path.rglob("*") if path.is_file()
            ),
            "coremltools_version": ct.__version__,
            "torch_version": torch.__version__,
        }
        float_path.with_suffix(".report.json").write_text(json.dumps(report, indent=2) + "\n")
        return report

    if precision_mode != "float32":
        raise ValueError("W8A8 export currently requires --precision float32")

    rows = _read_calibration(corpus_path, calibration_samples)
    field = "query" if input_type == "query" else "passage"
    calibration_data = [
        _encode_fixed(tokenizer, str(row[field]), prefix, sequence_length) for row in rows
    ]

    # Some fixed-shape padding paths are identically zero. Coremltools 9.0
    # derives a zero scale for those ranges and then rejects its own quantize
    # op. A unit scale with zero payload is the exact encoding of that range.
    original_quantize = optimize_utils.quantize_weight_by_dtype
    original_legacy_quantize = optimize_utils.quantize_weight

    def stable_quantize(*args, **kwargs):
        quantized, scale, zero_point = original_quantize(*args, **kwargs)
        invalid = ~np.isfinite(scale) | (scale == 0)
        if np.any(invalid):
            print(
                "stabilizing zero-range activation statistics: "
                f"range={np.asarray(args[0]).tolist()} scale={np.asarray(scale).tolist()}",
                file=sys.stderr,
            )
            scale = np.where(invalid, 1, scale).astype(scale.dtype)
            quantized = np.where(invalid, 0, quantized).astype(quantized.dtype)
        return quantized, scale, zero_point

    def stable_legacy_quantize(*args, **kwargs):
        quantized, scale, zero_point = original_legacy_quantize(*args, **kwargs)
        invalid = ~np.isfinite(scale) | (scale == 0)
        if np.any(invalid):
            scale = np.where(invalid, 1, scale)
            quantized = np.where(invalid, 0, quantized).astype(quantized.dtype)
        # coremltools 9's prefix activation pass preserves the FP16 dtype of
        # calibration statistics even when the converted MIL activation is
        # FP32. The quantize op requires those dtypes to match.
        return quantized, np.asarray(scale, dtype=np.float32), zero_point

    optimize_utils.quantize_weight_by_dtype = stable_quantize
    optimize_utils.quantize_weight = stable_legacy_quantize
    try:
        activation_quantizer = coreml.OptimizationConfig(
            op_type_configs={
                "conv": coreml.OpLinearQuantizerConfig(mode="linear_symmetric", dtype="int8"),
                "linear": coreml.OpLinearQuantizerConfig(mode="linear_symmetric", dtype="int8"),
            }
        )
        weight_quantizer = coreml.OptimizationConfig(
            global_config=coreml.OpLinearQuantizerConfig(mode="linear_symmetric", dtype="int8")
        )
        started = time.perf_counter()
        activation_quantized = coreml.linear_quantize_activations(
            float_model,
            activation_quantizer,
            calibration_data,
            calibration_op_group_size=100,
        )
        activation_path = output_path.with_name(output_path.stem + "-a8.mlpackage")
        activation_quantized.save(activation_path)
        activation_graph = ct.models.MLModel(
            activation_quantized.get_spec(),
            weights_dir=activation_quantized.weights_dir,
            skip_model_load=True,
        )
        w8a8_model = coreml.linear_quantize_weights(activation_graph, weight_quantizer)
        quantize_seconds = time.perf_counter() - started
    finally:
        optimize_utils.quantize_weight_by_dtype = original_quantize
        optimize_utils.quantize_weight = original_legacy_quantize

    output_path.parent.mkdir(parents=True, exist_ok=True)
    w8a8_model.save(output_path)
    cpu_model = ct.models.MLModel(str(output_path), compute_units=ct.ComputeUnit.CPU_ONLY)
    prediction = cpu_model.predict(sample)["embedding"]
    prediction_norm = float(np.linalg.norm(prediction))
    cosine = None
    if reference_norm > 0 and prediction_norm > 0:
        cosine = float(np.sum(reference * prediction) / (reference_norm * prediction_norm))
    report = {
        "model": str(model_path),
        "artifact": str(output_path),
        "visibility": "private-local-only",
        "quantization": "Core ML calibrated W8A8 conv/linear with FP32 residual path",
        "float_control_cosine": float_cosine,
        "runtime_postprocessing": "L2 normalize the returned pooled embedding",
        "input_type": input_type,
        "sequence_length": sequence_length,
        "calibration_samples": len(calibration_data),
        "minimum_deployment_target": "iOS18",
        "trace_seconds": trace_seconds,
        "convert_seconds": convert_seconds,
        "quantize_seconds": quantize_seconds,
        "trace_vs_w8a8_cosine": cosine,
        "trace_embedding_norm": reference_norm,
        "w8a8_embedding_norm": prediction_norm,
        "artifact_bytes": sum(
            path.stat().st_size for path in output_path.rglob("*") if path.is_file()
        ),
        "coremltools_version": ct.__version__,
        "torch_version": torch.__version__,
    }
    output_path.with_suffix(".report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--calibration-corpus", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--calibration-samples", type=int, default=32)
    parser.add_argument("--shapes", nargs="+", default=("query:128", "passage:512"))
    parser.add_argument(
        "--precision",
        choices=("float32", "float16", "hybrid-conv-fp32", "hybrid-late-fp32"),
        default="float32",
    )
    parser.add_argument("--float-only", action="store_true")
    args = parser.parse_args()
    reports = []
    for shape in args.shapes:
        input_type, length = shape.split(":", 1)
        if input_type not in {"query", "passage"}:
            raise ValueError(f"unsupported fixed shape: {shape}")
        name = f"lfm25-230m-code-{input_type}-{length}-w8a8.mlpackage"
        reports.append(
            export_shape(
                args.model,
                args.calibration_corpus,
                args.output_root / name,
                input_type=input_type,
                sequence_length=int(length),
                calibration_samples=args.calibration_samples,
                precision_mode=args.precision,
                float_only=args.float_only,
            )
        )
    print(json.dumps(reports, indent=2))


if __name__ == "__main__":
    main()
