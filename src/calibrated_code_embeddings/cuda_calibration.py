"""CUDA calibration backend that emits byte-compatible native MLX MX tensors."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import time
from pathlib import Path

from .calibration import MXFP4_GROUP_SIZE, calibration_tokens
from .cuda_compat import require_pascal_cuda


def e2m1_codes(values, torch):
    absolute = torch.abs(values)
    magnitude = torch.where(
        absolute > 5.0,
        7,
        torch.where(
            absolute >= 3.5,
            6,
            torch.where(
                absolute > 2.5,
                5,
                torch.where(
                    absolute >= 1.75,
                    4,
                    torch.where(
                        absolute > 1.25,
                        3,
                        torch.where(absolute >= 0.75, 2, torch.where(absolute > 0.25, 1, 0)),
                    ),
                ),
            ),
        ),
    ).to(torch.uint8)
    return magnitude | ((values < 0).to(torch.uint8) * 8)


def e4m3_codes(values, torch):
    """Encode saturated E4M3FN values in the byte layout consumed by MLX MXFP8."""
    maximum = torch.tensor(448.0, device=values.device)
    clipped = torch.clamp(values, -maximum, maximum)
    return clipped.to(torch.float8_e4m3fn).view(torch.uint8)


def pack_codes(codes, bits, torch):
    values_per_word = 32 // bits
    reshaped = codes.reshape(
        *codes.shape[:-1], codes.shape[-1] // values_per_word, values_per_word
    ).to(torch.int64)
    shifts = torch.arange(0, 32, bits, device=codes.device, dtype=torch.int64)
    return torch.sum(reshaped << shifts, dim=-1).to(torch.uint32)


def quantize_matrix(weight, hessian, *, mode, offsets, row_chunk, damp, torch):
    rows, columns = weight.shape
    groups = columns // MXFP4_GROUP_SIZE
    diagonal_mean = torch.diagonal(hessian, dim1=-2, dim2=-1).mean(dim=-1)
    damped = hessian.float() + (
        damp
        * diagonal_mean[:, None, None]
        * torch.eye(MXFP4_GROUP_SIZE, device=weight.device)[None]
    )
    inverse = torch.cholesky_inverse(torch.linalg.cholesky(damped))
    inverse_factor = torch.linalg.cholesky(inverse, upper=True)
    if mode == "mxfp4":
        bits = 4
        maximum = 6.0
        encode = e2m1_codes
        lut = torch.tensor(
            [
                0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
            ],
            device=weight.device,
        )
    elif mode == "mxfp8":
        bits = 8
        maximum = 448.0
        encode = e4m3_codes
        lut = (
            torch.arange(256, device=weight.device, dtype=torch.int16)
            .to(torch.uint8)
            .view(torch.float8_e4m3fn)
            .float()
        )
    else:
        raise ValueError(f"unsupported MX mode: {mode}")
    offset_tensor = torch.tensor(offsets, device=weight.device, dtype=torch.int32)
    packed_chunks = []
    scale_chunks = []
    totals = {"rtn": 0.0, "gptq": 0.0, "calibrated": 0.0}

    for row_start in range(0, rows, row_chunk):
        row_end = min(rows, row_start + row_chunk)
        original = weight[row_start:row_end].float().reshape(-1, groups, MXFP4_GROUP_SIZE)
        max_abs = original.abs().amax(dim=-1)
        safe = torch.where(max_abs == 0, maximum, max_abs)
        base_exp = torch.round(torch.log2(safe / maximum)).to(torch.int32)
        base_exp = torch.where(max_abs == 0, 0, base_exp)
        candidate_exp = torch.clamp(base_exp[..., None] + offset_tensor, -127, 127)
        candidate_scale_bytes = (candidate_exp + 127).to(torch.uint8)
        candidate_scales = torch.pow(2.0, candidate_exp.float())
        work = original[..., None, :].expand(-1, -1, len(offsets), -1).clone()
        codes = torch.zeros_like(work, dtype=torch.uint8)
        for column in range(MXFP4_GROUP_SIZE):
            column_codes = encode(work[..., column] / candidate_scales, torch)
            quantized = lut[column_codes.long()] * candidate_scales
            error = (work[..., column] - quantized) / inverse_factor[:, column, column][
                None, :, None
            ]
            codes[..., column] = column_codes
            if column + 1 < MXFP4_GROUP_SIZE:
                work[..., column + 1 :] -= (
                    error[..., None] * inverse_factor[:, column, column + 1 :][None, :, None, :]
                )

        dequantized = lut[codes.long()] * candidate_scales[..., None]
        error = dequantized - original[..., None, :]
        objective = torch.einsum("ogki,gij,ogkj->ogk", error, damped, error)
        zero_index = offsets.index(0)
        rtn_scales = candidate_scale_bytes[..., zero_index]
        decoded_rtn_scales = torch.pow(2.0, rtn_scales.float() - 127.0)
        rtn_codes = encode(original / decoded_rtn_scales[..., None], torch)
        rtn_error = lut[rtn_codes.long()] * decoded_rtn_scales[..., None] - original
        rtn_objective = torch.einsum("ogi,gij,ogj->og", rtn_error, damped, rtn_error)

        best = objective.argmin(dim=-1)
        best_objective = torch.gather(objective, -1, best[..., None]).squeeze(-1)
        best_codes = torch.gather(
            codes, -2, best[..., None, None].expand(-1, -1, 1, MXFP4_GROUP_SIZE)
        ).squeeze(-2)
        best_scales = torch.gather(candidate_scale_bytes, -1, best[..., None]).squeeze(-1)
        use_rtn = rtn_objective <= best_objective
        selected_codes = torch.where(use_rtn[..., None], rtn_codes, best_codes)
        selected_scales = torch.where(use_rtn, rtn_scales, best_scales)
        selected_objective = torch.minimum(rtn_objective, best_objective)
        packed_chunks.append(pack_codes(selected_codes.reshape(-1, columns), bits, torch).cpu())
        scale_chunks.append(selected_scales.cpu())
        totals["rtn"] += rtn_objective.sum().item()
        totals["gptq"] += objective[..., zero_index].sum().item()
        totals["calibrated"] += selected_objective.sum().item()

    return (
        torch.cat(packed_chunks),
        torch.cat(scale_chunks),
        {
            "weighted_error_rtn": totals["rtn"],
            "weighted_error_gptq_base_scale": totals["gptq"],
            "weighted_error_calibrated": totals["calibrated"],
            "improvement_vs_rtn": 1.0 - totals["calibrated"] / totals["rtn"],
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--revision")
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=64)
    parser.add_argument("--sequence-length", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--row-chunk", type=int, default=128)
    parser.add_argument("--damp", type=float, default=0.01)
    parser.add_argument("--scale-offsets", default="0,-1,-2,-3,-4,1,2")
    parser.add_argument("--mode", choices=("mxfp4", "mxfp8"), default="mxfp4")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")

    import torch
    from huggingface_hub import snapshot_download
    from safetensors.torch import save_file
    from transformers import AutoModel, AutoTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    cuda_environment = require_pascal_cuda(
        torch, workload="MX calibration", require_bf16=True
    )
    requested_model = Path(args.model).expanduser()
    source = (
        requested_model.resolve()
        if requested_model.exists()
        else Path(snapshot_download(args.model, revision=args.revision))
    )
    tokenizer = AutoTokenizer.from_pretrained(source, trust_remote_code=True)
    token_array = calibration_tokens(args.corpus, tokenizer, args.samples, args.sequence_length)
    model = AutoModel.from_pretrained(
        source,
        trust_remote_code=True,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    ).cuda()
    model.eval()

    hessians = {}
    token_counts = {}
    handles = []
    quantizable = {}
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Linear) and module.weight.shape[-1] % 32 == 0:
            quantizable[name] = module
            groups = module.weight.shape[-1] // 32
            hessians[name] = torch.zeros((groups, 32, 32), device="cuda")
            token_counts[name] = 0

            def capture(_module, inputs, _output, *, layer_name=name):
                values = inputs[0].detach().reshape(-1, inputs[0].shape[-1]).float()
                grouped = values.reshape(-1, values.shape[-1] // 32, 32)
                hessians[layer_name].add_(torch.einsum("tgi,tgj->gij", grouped, grouped))
                token_counts[layer_name] += values.shape[0]

            handles.append(module.register_forward_hook(capture))

    with torch.inference_mode():
        for start in range(0, len(token_array), args.batch_size):
            batch = torch.as_tensor(
                token_array[start : start + args.batch_size], device="cuda", dtype=torch.long
            )
            model(input_ids=batch, attention_mask=torch.ones_like(batch), use_cache=False)
    for handle in handles:
        handle.remove()

    offsets = tuple(int(value) for value in args.scale_offsets.split(","))
    output_state = {
        name: value.detach().cpu().contiguous()
        for name, value in model.state_dict().items()
        if not any(name == f"{layer_name}.weight" for layer_name in quantizable)
    }
    layers = []
    started = time.perf_counter()
    for index, (name, module) in enumerate(quantizable.items(), start=1):
        layer_started = time.perf_counter()
        packed, scales, metrics = quantize_matrix(
            module.weight,
            hessians.pop(name),
            mode=args.mode,
            offsets=offsets,
            row_chunk=args.row_chunk,
            damp=args.damp,
            torch=torch,
        )
        output_state[f"{name}.weight"] = packed.contiguous()
        output_state[f"{name}.scales"] = scales.contiguous()
        layer = {
            "path": name,
            "shape": list(module.weight.shape),
            "calibration_tokens": token_counts[name],
            "layer_index": index,
            "layer_count": len(quantizable),
            "elapsed_seconds": time.perf_counter() - layer_started,
            **metrics,
        }
        layers.append(layer)
        print(json.dumps(layer), flush=True)

    config = json.loads((source / "config.json").read_text())
    config["quantization"] = {
        "group_size": MXFP4_GROUP_SIZE,
        "bits": 4 if args.mode == "mxfp4" else 8,
        "mode": args.mode,
        "algorithm": "activation_calibrated_block_gptq",
    }
    report = {
        "algorithm": f"activation_calibrated_block_gptq_{args.mode}_cuda",
        "scope": (
            "exact 32x32 Hessian and GPTQ error propagation within each "
            f"{args.mode.upper()} group"
        ),
        "source_model": args.model,
        "source_revision": args.revision,
        "corpus_sha256": hashlib.sha256(args.corpus.read_bytes()).hexdigest(),
        "calibration": {
            "samples": args.samples,
            "sequence_length": args.sequence_length,
            "tokens": int(token_array.size),
            "tokens_sha256": hashlib.sha256(token_array.tobytes()).hexdigest(),
            "damp": args.damp,
            "scale_offsets": offsets,
        },
        "weighted_error_rtn": sum(layer["weighted_error_rtn"] for layer in layers),
        "weighted_error_calibrated": sum(layer["weighted_error_calibrated"] for layer in layers),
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

    temporary = args.output.with_name(f".{args.output.name}.tmp-{os.getpid()}")
    temporary.mkdir(parents=True)
    try:
        save_file(output_state, temporary / "model.safetensors")
        for name in (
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
        ):
            if (source / name).exists():
                shutil.copy2(source / name, temporary / name)
        if (source / "1_Pooling").exists():
            shutil.copytree(source / "1_Pooling", temporary / "1_Pooling")
        modification_path = temporary / "MODIFICATIONS.md"
        modification_path.write_text(
            (modification_path.read_text() if modification_path.exists() else "")
            + "\nRESMP.DEV activation-calibrated the BF16 weights with block-GPTQ and "
            f"packed eligible linear layers as native group-32 MLX {args.mode.upper()}. "
            "Exact settings "
            "and hashes are recorded in `quantization_report.json`.\n"
        )
        (temporary / "config.json").write_text(json.dumps(config, indent=2) + "\n")
        (temporary / "quantization_report.json").write_text(json.dumps(report, indent=2) + "\n")
        os.replace(temporary, args.output)
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    print(json.dumps({key: value for key, value in report.items() if key != "layers"}, indent=2))


if __name__ == "__main__":
    main()
