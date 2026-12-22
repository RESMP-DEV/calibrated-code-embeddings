"""Pack a dynamic-MX CUDA calibration checkpoint as a native mixed MLX artifact."""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path


def pack_codes(codes, bits, torch):
    values_per_word = 32 // bits
    values = codes.reshape(codes.shape[0], -1, values_per_word).to(torch.int64)
    shifts = torch.arange(0, 32, bits, dtype=torch.int64)
    return torch.sum(values << shifts, dim=-1).to(torch.uint32)


def export_artifact(base: Path, checkpoint: Path, output: Path) -> dict[str, object]:
    import torch
    from safetensors.torch import load_file, save_file

    report = json.loads((checkpoint / "dynamic_dwq_report.json").read_text())
    configuration = report["configuration"]
    low_mode = str(configuration["low_mode"])
    high_mode = str(configuration["high_mode"])
    low_bits = int(configuration["low_bits"])
    high_bits = int(configuration["high_bits"])
    group_size = int(configuration["group_size"])
    supported = (low_mode, high_mode) == ("mxfp4", "mxfp8") or (
        low_mode == high_mode == "affine"
    )
    if not supported:
        raise ValueError("export supports MXFP4/MXFP8 or affine/affine mixed precision")
    if "mxfp" in low_mode and group_size != 32:
        raise ValueError("native MX formats require group size 32")
    high_layers = set(report["high_precision_layers"])
    weights = load_file(base / "model.safetensors")
    learned = load_file(checkpoint / "dwq_state.safetensors")
    layers = sorted(key.removesuffix(".codes") for key in learned if key.endswith(".codes"))
    for layer in layers:
        bits = high_bits if layer in high_layers else low_bits
        codes = learned[f"{layer}.codes"]
        weights[f"{layer}.weight"] = pack_codes(codes, bits, torch).contiguous()
        weights[f"{layer}.scales"] = learned[f"{layer}.scales"].squeeze(-1).contiguous()
        bias_key = f"{layer}.biases"
        if bias_key in learned:
            weights[bias_key] = learned[bias_key].squeeze(-1).contiguous()

    temporary = output.with_name(f".{output.name}.tmp-{os.getpid()}")
    shutil.copytree(base, temporary)
    try:
        save_file(weights, temporary / "model.safetensors")
        config = json.loads((temporary / "config.json").read_text())
        config["quantization"] = {
            "group_size": group_size,
            "bits": low_bits,
            "mode": low_mode,
            "algorithm": "retrieval_dynamic_quant_projected_dwq",
            "high_precision": {
                "group_size": group_size,
                "bits": high_bits,
                "mode": high_mode,
                "layers": sorted(high_layers),
            },
        }
        (temporary / "config.json").write_text(json.dumps(config, indent=2) + "\n")
        shutil.copy2(
            checkpoint / "dynamic_dwq_report.json", temporary / "dynamic_dwq_report.json"
        )
        modifications = temporary / "MODIFICATIONS.md"
        modifications.write_text(
            (modifications.read_text() if modifications.exists() else "")
            + "\nRESMP.DEV assigned eligible linear layers to mixed-precision MLX "
            f"{low_mode.upper()} or {high_mode.upper()} using retrieval-logit gradient "
            "sensitivity. Learned DWQ quantization parameters and exact validation "
            "receipts are recorded in `dynamic_dwq_report.json`.\n"
        )
        os.replace(temporary, output)
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    return {
        "output": str(output),
        "layers": len(layers),
        "low_mode": low_mode,
        "low_precision_layers": len(layers) - len(high_layers),
        "high_mode": high_mode,
        "high_precision_layers": len(high_layers),
        "achieved_weight_bpw": report["achieved_weight_bpw"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")
    print(json.dumps(export_artifact(args.base, args.checkpoint, args.output), indent=2))


if __name__ == "__main__":
    main()
