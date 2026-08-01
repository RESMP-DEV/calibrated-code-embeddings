"""Create a matched data-free native MLX MXFP4 or MXFP8 control artifact."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from .calibration import MXFP4_BITS, MXFP4_GROUP_SIZE, _mlx, _save_artifact, _source_body


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=("mxfp4", "mxfp8"), default="mxfp4")
    args = parser.parse_args()
    mx, nn, _, _ = _mlx()
    model, _tokenizer, config = _source_body(args.model)
    started = time.perf_counter()
    nn.quantize(
        model,
        group_size=MXFP4_GROUP_SIZE,
        bits=MXFP4_BITS if args.mode == "mxfp4" else 8,
        mode=args.mode,
        class_predicate=lambda _path, module: (
            isinstance(module, nn.Linear) and module.weight.shape[-1] % MXFP4_GROUP_SIZE == 0
        ),
    )
    mx.eval(model.parameters())
    config["quantization"] = {
        "group_size": MXFP4_GROUP_SIZE,
        "bits": MXFP4_BITS if args.mode == "mxfp4" else 8,
        "mode": args.mode,
        "algorithm": "native_rtn",
    }
    report = {
        "algorithm": f"native_mlx_{args.mode}_rtn",
        "source_model": str(args.model),
        "elapsed_seconds": time.perf_counter() - started,
        "peak_memory_bytes": mx.get_peak_memory(),
    }
    _save_artifact(args.output, args.model, model, config, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
