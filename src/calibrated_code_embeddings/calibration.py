"""Activation-calibrated block-GPTQ conversion into native MLX MXFP4."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import time
from collections.abc import Iterable
from pathlib import Path

import numpy as np

MXFP4_GROUP_SIZE = 32
MXFP4_BITS = 4


def _mlx():
    try:
        import mlx.core as mx
        import mlx.nn as nn
        from mlx.utils import tree_flatten, tree_unflatten
    except ImportError as error:  # pragma: no cover
        raise RuntimeError("install the 'mlx' optional dependency") from error
    return mx, nn, tree_flatten, tree_unflatten


def _e2m1_codes(values, mx):
    """Encode with MLX's E2M1 midpoint/tie contract."""
    absolute = mx.abs(values)
    magnitude = mx.where(
        absolute > 5.0,
        7,
        mx.where(
            absolute >= 3.5,
            6,
            mx.where(
                absolute > 2.5,
                5,
                mx.where(
                    absolute >= 1.75,
                    4,
                    mx.where(
                        absolute > 1.25,
                        3,
                        mx.where(absolute >= 0.75, 2, mx.where(absolute > 0.25, 1, 0)),
                    ),
                ),
            ),
        ),
    ).astype(mx.uint8)
    return magnitude | ((values < 0).astype(mx.uint8) * 8)


def _e2m1_lut(mx):
    return mx.array(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        dtype=mx.float32,
    )


def _scale_values(scale_bytes, mx):
    return mx.power(mx.array(2.0, dtype=mx.float32), scale_bytes.astype(mx.float32) - 127.0)


def _pack_codes(codes, mx):
    reshaped = codes.reshape(*codes.shape[:-1], codes.shape[-1] // 8, 8).astype(mx.uint32)
    shifts = mx.arange(0, 32, 4, dtype=mx.uint32)
    return mx.sum(reshaped << shifts, axis=-1).astype(mx.uint32)


def _damped_inverse_factor(hessian, damp: float, mx):
    diagonal_mean = mx.mean(mx.diagonal(hessian, axis1=-2, axis2=-1), axis=-1)
    damped = hessian.astype(mx.float32) + (
        damp * diagonal_mean[:, None, None] * mx.eye(MXFP4_GROUP_SIZE, dtype=mx.float32)[None]
    )
    # Cholesky of H^-1 is the GPTQ error-propagation factor.
    with mx.stream(mx.cpu):
        lower = mx.linalg.cholesky(damped)
        inverse = mx.linalg.cholesky_inv(lower)
        factor = mx.linalg.cholesky(inverse, upper=True)
    mx.eval(damped, factor)
    return damped, factor


def quantize_matrix_block_gptq_mxfp4(
    weight,
    hessian,
    *,
    scale_offsets: Iterable[int] = (0, -1, -2, -3, -4, 1, 2),
    row_chunk: int = 64,
    damp: float = 0.01,
):
    """Run GPTQ within native 32-value MXFP4 groups and calibrate E8M0 scales.

    The 32x32 activation Hessian is exact within each hardware quantization group.
    Cross-group Hessian terms are intentionally omitted, keeping calibration bounded
    while preserving native MLX packing. Native round-to-nearest is always included
    as a fallback candidate, so the measured calibration objective cannot regress.
    """
    mx, _, _, _ = _mlx()
    if weight.ndim != 2 or weight.shape[1] % MXFP4_GROUP_SIZE:
        raise ValueError("weight must be rank 2 with input width divisible by 32")
    rows, columns = weight.shape
    groups = columns // MXFP4_GROUP_SIZE
    if hessian.shape != (groups, MXFP4_GROUP_SIZE, MXFP4_GROUP_SIZE):
        raise ValueError(f"invalid Hessian shape {hessian.shape}")
    offsets = tuple(dict.fromkeys(int(value) for value in scale_offsets))
    if 0 not in offsets:
        raise ValueError("scale offsets must include zero")

    damped_hessian, inverse_factor = _damped_inverse_factor(hessian, damp, mx)
    lut = _e2m1_lut(mx)
    offset_array = mx.array(offsets, dtype=mx.int32)
    packed_chunks = []
    scale_chunks = []
    total_rtn = 0.0
    total_gptq = 0.0
    total_calibrated = 0.0

    for row_start in range(0, rows, row_chunk):
        row_end = min(rows, row_start + row_chunk)
        original = (
            weight[row_start:row_end]
            .astype(mx.float32)
            .reshape(row_end - row_start, groups, MXFP4_GROUP_SIZE)
        )
        max_abs = mx.max(mx.abs(original), axis=-1)
        safe = mx.where(max_abs == 0, 6.0, max_abs)
        base_exp = mx.round(mx.log2(safe / 6.0)).astype(mx.int32)
        base_exp = mx.where(max_abs == 0, 0, base_exp)
        candidate_exp = mx.clip(base_exp[..., None] + offset_array, -127, 127)
        candidate_scale_bytes = (candidate_exp + 127).astype(mx.uint8)
        candidate_scales = _scale_values(candidate_scale_bytes, mx)

        work = mx.broadcast_to(
            original[..., None, :],
            (*original.shape[:-1], len(offsets), MXFP4_GROUP_SIZE),
        )
        gptq_codes = mx.zeros(work.shape, dtype=mx.uint8)
        for column in range(MXFP4_GROUP_SIZE):
            normalized = work[..., column] / candidate_scales
            codes = _e2m1_codes(normalized, mx)
            quantized = lut[codes.astype(mx.int32)] * candidate_scales
            error = (work[..., column] - quantized) / inverse_factor[:, column, column][
                None, :, None
            ]
            gptq_codes[..., column] = codes
            if column + 1 < MXFP4_GROUP_SIZE:
                work[..., column + 1 :] -= (
                    error[..., None] * inverse_factor[:, column, column + 1 :][None, :, None, :]
                )
            mx.eval(work, gptq_codes)

        gptq_dequant = lut[gptq_codes.astype(mx.int32)] * candidate_scales[..., None]
        gptq_error = gptq_dequant - original[..., None, :]
        gptq_objective = mx.einsum("ogki,gij,ogkj->ogk", gptq_error, damped_hessian, gptq_error)

        rtn_scale_bytes = candidate_scale_bytes[..., offsets.index(0)]
        rtn_codes = _e2m1_codes(original / _scale_values(rtn_scale_bytes, mx)[..., None], mx)
        rtn_dequant = (
            lut[rtn_codes.astype(mx.int32)] * _scale_values(rtn_scale_bytes, mx)[..., None]
        )
        rtn_error = rtn_dequant - original
        rtn_objective = mx.einsum("ogi,gij,ogj->og", rtn_error, damped_hessian, rtn_error)

        best = mx.argmin(gptq_objective, axis=-1)
        best_objective = mx.take_along_axis(gptq_objective, best[..., None], axis=-1).squeeze(-1)
        best_codes = mx.take_along_axis(
            gptq_codes,
            best[..., None, None],
            axis=-2,
        ).squeeze(-2)
        best_scales = mx.take_along_axis(candidate_scale_bytes, best[..., None], axis=-1).squeeze(
            -1
        )
        use_rtn = rtn_objective <= best_objective
        selected_codes = mx.where(use_rtn[..., None], rtn_codes, best_codes)
        selected_scales = mx.where(use_rtn, rtn_scale_bytes, best_scales)
        selected_objective = mx.minimum(rtn_objective, best_objective)

        zero_gptq = gptq_objective[..., offsets.index(0)]
        packed = _pack_codes(selected_codes.reshape(row_end - row_start, columns), mx)
        mx.eval(packed, selected_scales, rtn_objective, zero_gptq, selected_objective)
        packed_chunks.append(packed)
        scale_chunks.append(selected_scales)
        total_rtn += float(mx.sum(rtn_objective).item())
        total_gptq += float(mx.sum(zero_gptq).item())
        total_calibrated += float(mx.sum(selected_objective).item())

    return (
        mx.concatenate(packed_chunks, axis=0),
        mx.concatenate(scale_chunks, axis=0),
        {
            "weighted_error_rtn": total_rtn,
            "weighted_error_gptq_base_scale": total_gptq,
            "weighted_error_calibrated": total_calibrated,
            "improvement_vs_rtn": 0.0 if total_rtn == 0 else 1.0 - total_calibrated / total_rtn,
        },
    )


def calibration_tokens(corpus: Path, tokenizer, samples: int, sequence_length: int) -> np.ndarray:
    token_stream: list[int] = []
    eos = tokenizer.eos_token_id
    with corpus.open() as source:
        for line in source:
            row = json.loads(line)
            token_stream.extend(tokenizer.encode(row["passage_input"], add_special_tokens=True))
            if eos is not None:
                token_stream.append(eos)
            if len(token_stream) >= samples * sequence_length:
                break
    required = samples * sequence_length
    if len(token_stream) < required:
        raise ValueError(f"corpus produced {len(token_stream)} tokens, need {required}")
    return np.asarray(token_stream[:required], dtype=np.int32).reshape(samples, sequence_length)


def _source_body(model_path: Path):
    mx, _, _, _ = _mlx()
    from transformers import AutoTokenizer

    config = json.loads((model_path / "config.json").read_text())
    weights = mx.load(str(model_path / "model.safetensors"))
    if config.get("model_type") == "lfm2":
        from .lfm2_encoder import build_lfm2_encoder, normalize_lfm2_weights

        model = build_lfm2_encoder(config)
        weights = normalize_lfm2_weights(dict(weights))
    elif config.get("model_type") == "qwen2":
        from mlx_lm.models.qwen2 import ModelArgs, Qwen2Model

        model = Qwen2Model(ModelArgs.from_dict(config))
        weights = {key: value for key, value in weights.items() if "rotary_emb.inv_freq" not in key}
    else:
        raise ValueError(f"unsupported model_type: {config.get('model_type')}")
    model.load_weights(list(weights.items()), strict=True)
    model.eval()
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    mx.eval(model.parameters())
    return model, tokenizer, config


def quantize_model(
    model,
    tokens,
    *,
    batch_size: int,
    row_chunk: int,
    damp: float,
    scale_offsets: tuple[int, ...],
) -> list[dict[str, object]]:
    mx, nn, tree_flatten, tree_unflatten = _mlx()

    class HessianCatcher(nn.Module):
        def __init__(self, module):
            super().__init__()
            self.module = module
            self.groups = module.weight.shape[-1] // MXFP4_GROUP_SIZE
            self.hessian = mx.zeros(
                (self.groups, MXFP4_GROUP_SIZE, MXFP4_GROUP_SIZE), dtype=mx.float32
            )
            self.tokens = 0

        def __call__(self, values, *args, **kwargs):
            flat = values.reshape(-1, values.shape[-1]).astype(mx.float32)
            grouped = flat.reshape(-1, self.groups, MXFP4_GROUP_SIZE)
            self.hessian = self.hessian + mx.einsum("tgi,tgj->gij", grouped, grouped)
            self.tokens += flat.shape[0]
            return self.module(values, *args, **kwargs)

    catchers = []
    for key, module in tree_flatten(model.leaf_modules(), is_leaf=nn.Module.is_module):
        if type(module) is nn.Linear and module.weight.shape[-1] % MXFP4_GROUP_SIZE == 0:
            catcher = HessianCatcher(module)
            catchers.append((key, catcher))
    model.update_modules(tree_unflatten(catchers))

    for start in range(0, len(tokens), batch_size):
        hidden = model(mx.array(tokens[start : start + batch_size]))
        mx.eval(hidden, [catcher.hessian for _, catcher in catchers])
        del hidden

    report = []
    replacements = []
    for index, (key, catcher) in enumerate(catchers, start=1):
        started = time.perf_counter()
        packed, scales, metrics = quantize_matrix_block_gptq_mxfp4(
            catcher.module.weight,
            catcher.hessian,
            scale_offsets=scale_offsets,
            row_chunk=row_chunk,
            damp=damp,
        )
        quantized = catcher.module.to_quantized(
            group_size=MXFP4_GROUP_SIZE,
            bits=MXFP4_BITS,
            mode="mxfp4",
        )
        quantized.weight = packed
        quantized.scales = scales
        mx.eval(quantized.parameters())
        replacements.append((key, quantized))
        report.append(
            {
                "path": key,
                "shape": list(catcher.module.weight.shape),
                "calibration_tokens": catcher.tokens,
                "layer_index": index,
                "layer_count": len(catchers),
                "elapsed_seconds": time.perf_counter() - started,
                **metrics,
            }
        )
        print(json.dumps(report[-1]), flush=True)
    model.update_modules(tree_unflatten(replacements))
    return report


def _save_artifact(output: Path, source: Path, model, config: dict[str, object], report: dict):
    mx, _, tree_flatten, _ = _mlx()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite {output}")
    temporary = output.with_name(f".{output.name}.tmp-{os.getpid()}")
    temporary.mkdir(parents=True)
    try:
        weights = dict(tree_flatten(model.parameters()))
        mx.save_safetensors(str(temporary / "model.safetensors"), weights)
        metadata_files = (
            "vocab.json",
            "merges.txt",
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "chat_template.jinja",
            "embedding_config.json",
            "training_report.json",
            "config_sentence_transformers.json",
            "modules.json",
            "modeling_lfm2_bidirectional.py",
            "LICENSE",
            "LICENSE.md",
            "NOTICE",
            "NOTICE.txt",
            "MODIFICATIONS.md",
        )
        for name in metadata_files:
            if (source / name).exists():
                shutil.copy2(source / name, temporary / name)
        if (source / "1_Pooling").exists():
            shutil.copytree(source / "1_Pooling", temporary / "1_Pooling")
        modification_path = temporary / "MODIFICATIONS.md"
        quantization = config.get("quantization", {})
        mode = str(quantization.get("mode", "mxfp4")).upper()
        modification_path.write_text(
            (modification_path.read_text() if modification_path.exists() else "")
            + "\nRESMP.DEV activation-calibrated the BF16 weights with block-GPTQ and "
            f"packed eligible linear layers as native group-32 MLX {mode}. Exact settings "
            "and hashes are recorded in `quantization_report.json`.\n"
        )
        (temporary / "config.json").write_text(json.dumps(config, indent=2, sort_keys=True) + "\n")
        (temporary / "quantization_report.json").write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n"
        )
        os.replace(temporary, output)
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=64)
    parser.add_argument("--sequence-length", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--row-chunk", type=int, default=64)
    parser.add_argument("--damp", type=float, default=0.01)
    parser.add_argument("--scale-offsets", default="0,-1,-2,-3,-4,1,2")
    args = parser.parse_args()

    mx, _, _, _ = _mlx()
    if mx.metal.is_available():
        mx.set_wired_limit(mx.device_info()["max_recommended_working_set_size"])
    model, tokenizer, config = _source_body(args.model)
    token_array = calibration_tokens(args.corpus, tokenizer, args.samples, args.sequence_length)
    offsets = tuple(int(value) for value in args.scale_offsets.split(","))
    started = time.perf_counter()
    layers = quantize_model(
        model,
        token_array,
        batch_size=args.batch_size,
        row_chunk=args.row_chunk,
        damp=args.damp,
        scale_offsets=offsets,
    )
    config["quantization"] = {
        "group_size": MXFP4_GROUP_SIZE,
        "bits": MXFP4_BITS,
        "mode": "mxfp4",
        "algorithm": "activation_calibrated_block_gptq",
    }
    report = {
        "algorithm": "activation_calibrated_block_gptq_mxfp4",
        "scope": "exact 32x32 Hessian and GPTQ error propagation within each MXFP4 group",
        "source_model": str(args.model),
        "corpus": str(args.corpus),
        "calibration": {
            "samples": args.samples,
            "sequence_length": args.sequence_length,
            "tokens": int(token_array.size),
            "tokens_sha256": hashlib.sha256(token_array.tobytes()).hexdigest(),
            "damp": args.damp,
            "scale_offsets": offsets,
        },
        "weighted_error_rtn": sum(float(layer["weighted_error_rtn"]) for layer in layers),
        "weighted_error_calibrated": sum(
            float(layer["weighted_error_calibrated"]) for layer in layers
        ),
        "elapsed_seconds": time.perf_counter() - started,
        "peak_memory_bytes": mx.get_peak_memory(),
        "layers": layers,
    }
    report["improvement_vs_rtn"] = 1.0 - (
        report["weighted_error_calibrated"] / report["weighted_error_rtn"]
    )
    _save_artifact(args.output, args.model, model, config, report)
    print(json.dumps({key: value for key, value in report.items() if key != "layers"}, indent=2))


if __name__ == "__main__":
    main()
