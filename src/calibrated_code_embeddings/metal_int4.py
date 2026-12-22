"""Build a Metal-4-native signed-INT4 FFN quality-control artifact.

The dense ``model.safetensors`` contains dequantized weights so the existing MLX
encoder can measure retrieval quality without pretending that MLX executes this
format.  ``metal_int4.safetensors`` separately contains the exact K-major packed
nibbles and group-major FP16 scales consumed by the Metal 4 MPP kernel.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
from pathlib import Path

import numpy as np

TARGET_SUFFIXES = (".feed_forward.w1.weight", ".feed_forward.w3.weight")


def is_metal_int4_projection(name: str) -> bool:
    """Select only the paired gate/up projections used by the fused SwiGLU kernel."""
    return name.endswith(TARGET_SUFFIXES)


def projection_layer_index(name: str) -> int | None:
    if not is_metal_int4_projection(name):
        return None
    match = re.match(r"^layers\.(\d+)\.feed_forward\.w[13]\.weight$", name)
    return int(match.group(1)) if match else None


def symmetric_group_int4(
    weight: np.ndarray, group_size: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Quantize rows in input-axis groups to signed [-7, 7] INT4.

    The asymmetric -8 code is intentionally unused so positive and negative
    ranges share one scale.  Zero groups retain a zero scale and zero codes.
    """
    if weight.ndim != 2:
        raise ValueError(f"expected a matrix, got shape {weight.shape}")
    rows, columns = weight.shape
    if group_size <= 0 or columns % group_size:
        raise ValueError(f"input width {columns} is not divisible by group size {group_size}")
    groups = np.asarray(weight, dtype=np.float32).reshape(rows, -1, group_size)
    scales = np.max(np.abs(groups), axis=-1) / 7.0
    divisors = np.where(scales == 0, 1.0, scales)
    codes = np.rint(groups / divisors[..., None]).clip(-7, 7).astype(np.int8)
    restored = (codes.astype(np.float32) * scales[..., None]).reshape(rows, columns)
    return codes.reshape(rows, columns), scales.astype(np.float16), restored


def pack_mpp_int4(codes: np.ndarray) -> np.ndarray:
    """Pack signed codes into MTLTensor's K-major, output-contiguous nibble layout."""
    if codes.ndim != 2:
        raise ValueError(f"expected a matrix, got shape {codes.shape}")
    outputs, _inputs = codes.shape
    if outputs % 2:
        raise ValueError("MPP packed layout requires an even output width")
    if np.any(codes < -8) or np.any(codes > 7):
        raise ValueError("signed INT4 codes must be in [-8, 7]")
    k_major = np.bitwise_and(codes.T.astype(np.int16), 0xF).astype(np.uint8)
    return k_major[:, 0::2] | (k_major[:, 1::2] << 4)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_artifact(
    source: Path,
    output: Path,
    group_size: int,
    layer_indices: set[int] | None = None,
) -> dict[str, object]:
    try:
        import mlx.core as mx
    except ImportError as error:  # pragma: no cover - exercised in MLX environment
        raise RuntimeError("install the 'mlx' optional dependency") from error

    source = source.expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite {output}")
    source_weights_path = source / "model.safetensors"
    weights = dict(mx.load(str(source_weights_path)))
    selected = sorted(
        name
        for name in weights
        if is_metal_int4_projection(name)
        and (layer_indices is None or projection_layer_index(name) in layer_indices)
    )
    if not selected:
        raise ValueError("source artifact has no LFM2.5 gate/up projections")

    dense_weights = dict(weights)
    payload: dict[str, object] = {}
    layers: list[dict[str, object]] = []
    for name in selected:
        original = np.asarray(weights[name].astype(mx.float32))
        codes, scales, restored = symmetric_group_int4(original, group_size)
        packed = pack_mpp_int4(codes)
        dense_weights[name] = mx.array(restored).astype(weights[name].dtype)
        payload[f"{name}.packed_weight"] = mx.array(packed)
        # The kernel indexes group * output_width + output column.
        payload[f"{name}.scales"] = mx.array(np.ascontiguousarray(scales.T))
        error = restored - original
        layers.append(
            {
                "path": name,
                "shape": list(original.shape),
                "packed_shape": list(packed.shape),
                "scale_shape": list(scales.T.shape),
                "mse": float(np.mean(np.square(error), dtype=np.float64)),
                "maximum_absolute_error": float(np.max(np.abs(error))),
            }
        )

    # Materialize before saving so per-layer NumPy buffers can be reclaimed and
    # the output receipt reflects a completed graph rather than lazy expressions.
    mx.eval(*dense_weights.values(), *payload.values())

    temporary = output.with_name(f".{output.name}.tmp-{os.getpid()}")
    temporary.mkdir(parents=True)
    try:
        for item in source.iterdir():
            if item.name == "model.safetensors":
                continue
            destination = temporary / item.name
            if item.is_dir():
                shutil.copytree(item, destination)
            else:
                shutil.copy2(item, destination)
        dense_path = temporary / "model.safetensors"
        payload_path = temporary / "metal_int4.safetensors"
        mx.save_safetensors(str(dense_path), dense_weights)
        mx.save_safetensors(
            str(payload_path),
            payload,
            {
                "format": "metal4_mpp_signed_int4_symmetric",
                "layout": "weights=Kxceil(N/2),scales=groupsxN",
                "group_size": str(group_size),
            },
        )
        report: dict[str, object] = {
            "schema_version": 1,
            "format": "metal4_mpp_signed_int4_symmetric",
            "scope": "selected LFM2.5 feed_forward w1/w3 pairs; all other weights remain BF16",
            "quality_control": (
                "model.safetensors contains dense dequantized weights for matched MLX "
                "retrieval evaluation; it is not a compressed runtime artifact"
            ),
            "group_size": group_size,
            "layer_indices": sorted(
                {index for name in selected if (index := projection_layer_index(name)) is not None}
            ),
            "quantized_layers": len(selected),
            "source_model": str(source),
            "source_model_sha256": sha256_file(source_weights_path),
            "dense_model_sha256": sha256_file(dense_path),
            "metal_payload_sha256": sha256_file(payload_path),
            "layers": layers,
        }
        (temporary / "metal_int4_report.json").write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n"
        )
        modification_path = temporary / "MODIFICATIONS.md"
        existing = modification_path.read_text() if modification_path.exists() else ""
        modification_path.write_text(
            existing + "\nRESMP.DEV symmetrically fake-quantized only the LFM2.5 FFN gate/up "
            f"projections to signed group-{group_size} INT4 for a Metal 4 MPP "
            "quality experiment. The dense control and packed runtime payload are "
            "described in `metal_int4_report.json`.\n"
        )
        os.replace(temporary, output)
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--group-size",
        type=int,
        choices=(32, 64, 128, 256, 512, 1024),
        required=True,
    )
    parser.add_argument(
        "--layer-indices",
        help="comma-separated complete FFN layer pairs; default quantizes every layer",
    )
    args = parser.parse_args()
    layer_indices = (
        {int(value) for value in args.layer_indices.split(",")} if args.layer_indices else None
    )
    report = build_artifact(args.model, args.output, args.group_size, layer_indices)
    print(json.dumps({key: value for key, value in report.items() if key != "layers"}, indent=2))


if __name__ == "__main__":
    main()
