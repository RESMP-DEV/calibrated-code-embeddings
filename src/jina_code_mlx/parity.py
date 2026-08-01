"""Compare canonical Transformers and direct MLX embedding outputs."""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np

from .model import JinaCodeMLX, prepare_input


def torch_reference(model_path: Path, text: str, input_type: str) -> np.ndarray:
    import torch
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModel.from_pretrained(
        model_path,
        dtype=torch.bfloat16,
        attn_implementation="eager",
    )
    model.eval()
    encoded = tokenizer(prepare_input(text, input_type), return_tensors="pt")
    with torch.inference_mode():
        hidden = model(**encoded).last_hidden_state
        last_index = encoded["attention_mask"].sum(dim=1) - 1
        vector = hidden[torch.arange(hidden.shape[0]), last_index].float()
        vector = torch.nn.functional.normalize(vector, p=2, dim=-1)
    result = vector[0].cpu().numpy().copy()
    del hidden, vector, encoded, model
    gc.collect()
    return result


def compare(model_path: Path, text: str, input_type: str) -> dict[str, object]:
    started = time.perf_counter()
    reference = torch_reference(model_path, text, input_type)
    reference_seconds = time.perf_counter() - started

    started = time.perf_counter()
    mlx_model = JinaCodeMLX(model_path)
    loaded_seconds = time.perf_counter() - started
    started = time.perf_counter()
    candidate = np.asarray(
        mlx_model.encode([text], input_type=input_type).vectors[0], dtype=np.float32
    )
    mlx_seconds = time.perf_counter() - started

    cosine = float(np.dot(reference, candidate))
    difference = candidate - reference
    return {
        "model_path": str(model_path),
        "input_type": input_type,
        "dimensions": int(candidate.size),
        "cosine_similarity": cosine,
        "max_absolute_error": float(np.max(np.abs(difference))),
        "mean_squared_error": float(np.mean(np.square(difference))),
        "reference_norm": float(np.linalg.norm(reference)),
        "mlx_norm": float(np.linalg.norm(candidate)),
        "reference_seconds": reference_seconds,
        "mlx_load_seconds": loaded_seconds,
        "mlx_embed_seconds": mlx_seconds,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--text", default="How is N-gram deduplication implemented?")
    parser.add_argument("--input-type", choices=("query", "passage", "raw"), default="query")
    args = parser.parse_args()
    print(json.dumps(compare(args.model, args.text, args.input_type), indent=2))


if __name__ == "__main__":
    main()
