"""Calibrate Metal 4 signed INT4 FFN pairs on an explicit CUDA-12 P100 lane."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import time
from pathlib import Path

from .calibration import calibration_tokens
from .cuda_compat import require_pascal_cuda
from .metal_int4 import pack_mpp_int4, projection_layer_index, sha256_file


def quantize_symmetric_gptq(
    weight,
    hessian,
    *,
    group_size: int,
    scale_multipliers: tuple[float, ...],
    row_chunk: int,
    damp: float,
    torch,
):
    """GPTQ error propagation plus local symmetric-scale search."""
    rows, columns = weight.shape
    if columns % group_size:
        raise ValueError(f"input width {columns} is not divisible by {group_size}")
    groups = columns // group_size
    if hessian.shape != (groups, group_size, group_size):
        raise ValueError(
            f"expected Hessian {(groups, group_size, group_size)}, got {tuple(hessian.shape)}"
        )
    diagonal_mean = torch.diagonal(hessian, dim1=-2, dim2=-1).mean(dim=-1)
    damped = hessian.float() + (
        damp
        * diagonal_mean[:, None, None].clamp_min(torch.finfo(torch.float32).eps)
        * torch.eye(group_size, device=weight.device)[None]
    )
    inverse = torch.cholesky_inverse(torch.linalg.cholesky(damped))
    inverse_factor = torch.linalg.cholesky(inverse, upper=True)
    multipliers = torch.tensor(scale_multipliers, device=weight.device, dtype=torch.float32)
    code_chunks = []
    scale_chunks = []
    restored_chunks = []
    totals = {"rtn": 0.0, "calibrated": 0.0}

    for row_start in range(0, rows, row_chunk):
        row_end = min(rows, row_start + row_chunk)
        original = weight[row_start:row_end].float().reshape(-1, groups, group_size)
        base_scale = original.abs().amax(dim=-1).div(7.0)
        safe_scale = torch.where(base_scale == 0, torch.ones_like(base_scale), base_scale)
        candidate_scales = safe_scale[..., None] * multipliers
        work = original[..., None, :].expand(-1, -1, len(scale_multipliers), -1).clone()
        codes = torch.zeros_like(work, dtype=torch.int8)
        for column in range(group_size):
            column_codes = (
                torch.round(work[..., column] / candidate_scales).clamp(-7, 7).to(torch.int8)
            )
            quantized = column_codes.float() * candidate_scales
            error = (work[..., column] - quantized) / inverse_factor[:, column, column][
                None, :, None
            ]
            codes[..., column] = column_codes
            if column + 1 < group_size:
                work[..., column + 1 :] -= (
                    error[..., None] * inverse_factor[:, column, column + 1 :][None, :, None, :]
                )

        dequantized = codes.float() * candidate_scales[..., None]
        error = dequantized - original[..., None, :]
        objective = torch.einsum("ogki,gij,ogkj->ogk", error, damped, error)
        rtn_codes = torch.round(original / safe_scale[..., None]).clamp(-7, 7).to(torch.int8)
        rtn_dequantized = rtn_codes.float() * base_scale[..., None]
        rtn_error = rtn_dequantized - original
        rtn_objective = torch.einsum("ogi,gij,ogj->og", rtn_error, damped, rtn_error)

        best = objective.argmin(dim=-1)
        best_objective = torch.gather(objective, -1, best[..., None]).squeeze(-1)
        best_codes = torch.gather(
            codes, -2, best[..., None, None].expand(-1, -1, 1, group_size)
        ).squeeze(-2)
        best_scales = torch.gather(candidate_scales, -1, best[..., None]).squeeze(-1)
        use_rtn = rtn_objective <= best_objective
        selected_codes = torch.where(use_rtn[..., None], rtn_codes, best_codes)
        selected_scales = torch.where(use_rtn, base_scale, best_scales)
        restored = selected_codes.float() * selected_scales[..., None]
        code_chunks.append(selected_codes.reshape(-1, columns).cpu())
        scale_chunks.append(selected_scales.cpu())
        restored_chunks.append(restored.reshape(-1, columns).cpu())
        totals["rtn"] += rtn_objective.sum().item()
        totals["calibrated"] += torch.minimum(rtn_objective, best_objective).sum().item()

    return (
        torch.cat(code_chunks),
        torch.cat(scale_chunks),
        torch.cat(restored_chunks),
        {
            "weighted_error_rtn": totals["rtn"],
            "weighted_error_calibrated": totals["calibrated"],
            "improvement_vs_rtn": 1.0 - totals["calibrated"] / totals["rtn"],
        },
    )


def _copy_artifact(source: Path, temporary: Path) -> None:
    for item in source.iterdir():
        if item.name == "model.safetensors":
            continue
        destination = temporary / item.name
        if item.is_dir():
            shutil.copytree(item, destination)
        else:
            shutil.copy2(item, destination)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--layer-indices", default="10")
    parser.add_argument("--group-size", type=int, default=32)
    parser.add_argument("--samples", type=int, default=64)
    parser.add_argument("--sequence-length", type=int, default=384)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--row-chunk", type=int, default=128)
    parser.add_argument("--damp", type=float, default=0.01)
    parser.add_argument("--scale-multipliers", default="0.70,0.80,0.90,1.00,1.10,1.20")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")

    import torch
    from safetensors.torch import load_file, save_file
    from transformers import AutoModel, AutoTokenizer

    cuda_environment = require_pascal_cuda(
        torch,
        workload="Metal signed INT4 calibration",
        require_bf16=False,
        required_capability=(6, 0),
    )
    source = args.model.expanduser().resolve()
    layer_indices = {int(value) for value in args.layer_indices.split(",")}
    tokenizer = AutoTokenizer.from_pretrained(source, trust_remote_code=True)
    tokens = calibration_tokens(args.corpus, tokenizer, args.samples, args.sequence_length)
    model = (
        AutoModel.from_pretrained(
            source,
            trust_remote_code=True,
            dtype=torch.float16,
            attn_implementation="sdpa",
        )
        .cuda()
        .eval()
    )
    selected = {
        name: module
        for name, module in model.named_modules()
        if isinstance(module, torch.nn.Linear)
        and projection_layer_index(f"{name}.weight") in layer_indices
    }
    if len(selected) != 2 * len(layer_indices):
        raise ValueError(
            f"expected {2 * len(layer_indices)} gate/up projections, found {sorted(selected)}"
        )

    hessians = {}
    token_counts = {}
    handles = []
    for name, module in selected.items():
        groups = module.weight.shape[-1] // args.group_size
        hessians[name] = torch.zeros((groups, args.group_size, args.group_size), device="cuda")
        token_counts[name] = 0

        def capture(_module, inputs, _output, *, layer_name=name):
            values = inputs[0].detach().reshape(-1, inputs[0].shape[-1]).float()
            grouped = values.reshape(-1, values.shape[-1] // args.group_size, args.group_size)
            hessians[layer_name].add_(torch.einsum("tgi,tgj->gij", grouped, grouped))
            token_counts[layer_name] += values.shape[0]

        handles.append(module.register_forward_hook(capture))

    with torch.inference_mode():
        for start in range(0, len(tokens), args.batch_size):
            batch = torch.as_tensor(
                tokens[start : start + args.batch_size], device="cuda", dtype=torch.long
            )
            model(input_ids=batch, attention_mask=torch.ones_like(batch), use_cache=False)
    for handle in handles:
        handle.remove()

    source_state = load_file(source / "model.safetensors")
    payload = {}
    layers = []
    multipliers = tuple(float(value) for value in args.scale_multipliers.split(","))
    started = time.perf_counter()
    for name, module in sorted(selected.items()):
        layer_started = time.perf_counter()
        codes, scales, restored, metrics = quantize_symmetric_gptq(
            module.weight,
            hessians.pop(name),
            group_size=args.group_size,
            scale_multipliers=multipliers,
            row_chunk=args.row_chunk,
            damp=args.damp,
            torch=torch,
        )
        weight_name = f"{name}.weight"
        source_state[weight_name] = restored.to(source_state[weight_name].dtype).contiguous()
        packed = pack_mpp_int4(codes.numpy())
        payload[f"{weight_name}.packed_weight"] = torch.from_numpy(packed.copy())
        payload[f"{weight_name}.scales"] = scales.T.to(torch.float16).contiguous()
        layer = {
            "path": name,
            "shape": list(module.weight.shape),
            "calibration_tokens": token_counts[name],
            "elapsed_seconds": time.perf_counter() - layer_started,
            **metrics,
        }
        layers.append(layer)
        print(json.dumps(layer), flush=True)

    temporary = args.output.with_name(f".{args.output.name}.tmp-{os.getpid()}")
    temporary.mkdir(parents=True)
    try:
        _copy_artifact(source, temporary)
        dense_path = temporary / "model.safetensors"
        payload_path = temporary / "metal_int4.safetensors"
        save_file(source_state, dense_path)
        save_file(
            payload,
            payload_path,
            metadata={
                "format": "metal4_mpp_signed_int4_symmetric_gptq",
                "layout": "weights=Kxceil(N/2),scales=groupsxN",
                "group_size": str(args.group_size),
            },
        )
        report = {
            "schema_version": 1,
            "algorithm": "activation_calibrated_symmetric_int4_block_gptq",
            "group_size": args.group_size,
            "layer_indices": sorted(layer_indices),
            "source_model": str(source),
            "source_model_sha256": sha256_file(source / "model.safetensors"),
            "dense_model_sha256": sha256_file(dense_path),
            "metal_payload_sha256": sha256_file(payload_path),
            "corpus_sha256": hashlib.sha256(args.corpus.read_bytes()).hexdigest(),
            "calibration": {
                "samples": args.samples,
                "sequence_length": args.sequence_length,
                "tokens": int(tokens.size),
                "tokens_sha256": hashlib.sha256(tokens.tobytes()).hexdigest(),
                "damp": args.damp,
                "scale_multipliers": multipliers,
            },
            "weighted_error_rtn": sum(layer["weighted_error_rtn"] for layer in layers),
            "weighted_error_calibrated": sum(
                layer["weighted_error_calibrated"] for layer in layers
            ),
            "elapsed_seconds": time.perf_counter() - started,
            "cuda": {
                "device": torch.cuda.get_device_name(),
                "torch": torch.__version__,
                "peak_memory_bytes": torch.cuda.max_memory_allocated(),
                "compatibility": cuda_environment,
            },
            "layers": layers,
        }
        report["improvement_vs_rtn"] = 1.0 - (
            report["weighted_error_calibrated"] / report["weighted_error_rtn"]
        )
        (temporary / "metal_int4_report.json").write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n"
        )
        os.replace(temporary, args.output)
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    print(json.dumps({key: value for key, value in report.items() if key != "layers"}, indent=2))


if __name__ == "__main__":
    main()
