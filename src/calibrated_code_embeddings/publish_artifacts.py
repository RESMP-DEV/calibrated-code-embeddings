"""Assemble reproducible Hugging Face release artifacts and model cards."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from .manifest import build_manifest

CORPUS_RECEIPTS = {
    "train": (42626, "426ebfaad34b14d7627ba6e668ae36e08e548c9d057b0edc208bcfa6fe527629"),
    "validation": (5319, "9ac88b3138de4ca94c2ef3a87ccf19381fc76265c2bc9d65b4791983d0315096"),
    "test": (6995, "9ed10842a12132b6bfb5421df1e2f88dbcfbf6f6e960f36b22eb9ea6e3c72315"),
    "calibration": (4096, "ee9edaf80a6854c18053b96521090a51bdb76642abeb98618d7aed36e70b6de9"),
}


def _read(path: Path) -> dict[str, object]:
    return json.loads(path.read_text())


def stage_artifact(source: Path, release_root: Path) -> Path:
    destination = release_root / source.name
    if destination.exists():
        raise FileExistsError(f"refusing to overwrite staged release {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(
        source,
        destination,
        ignore=shutil.ignore_patterns("*.mlpackage", "*.mlmodelc", "*.report.json"),
    )
    return destination


def _metric_row(label: str, result: dict[str, object]) -> str:
    slices = result["slices"]
    assert isinstance(slices, dict)
    all_metrics = slices["all"]
    python = slices["python"]
    typescript = slices["typescript"]
    assert isinstance(all_metrics, dict)
    assert isinstance(python, dict)
    assert isinstance(typescript, dict)
    size = result.get("artifact_bytes")
    size_text = f"{int(size) / 1_000_000:.1f} MB" if size is not None else "service"
    return (
        f"| {label} | {float(all_metrics['mrr']):.4f} | "
        f"{float(all_metrics['recall_at_1']):.4f} | "
        f"{float(all_metrics['recall_at_5']):.4f} | "
        f"{float(all_metrics['recall_at_10']):.4f} | "
        f"{float(all_metrics['ndcg_at_10']):.4f} | "
        f"{float(python['mrr']):.4f} | {float(typescript['mrr']):.4f} | {size_text} |"
    )


def _card(
    artifact: Path,
    size: str,
    variant: str,
    results: list[tuple[str, dict[str, object]]],
    cuda_result: dict[str, object],
    bootstrap: dict[str, object],
) -> str:
    training = _read(artifact / "training_report.json")
    training_rows = int(training["train_rows"])
    source_training_rows = int(training["source_train_rows"])
    base_model = str(training["source_model"])
    revision = str(training["source_revision"])
    quantized = variant in {"MXFP4-GPTQ", "MXFP8-GPTQ"}
    quantization_mode = variant.split("-")[0].lower() if quantized else None
    tags = (
        f"mlx, {quantization_mode}, gptq, quantized"
        if quantized
        else "transformers, pytorch, bf16"
    )
    library_name = "mlx" if quantized else "transformers"
    rows = "\n".join(_metric_row(label, result) for label, result in results)
    cuda = cuda_result["cuda"]
    assert isinstance(cuda, dict)
    cuda_metrics = cuda_result["slices"]
    assert isinstance(cuda_metrics, dict)
    cuda_all = cuda_metrics["all"]
    assert isinstance(cuda_all, dict)
    cuda_receipt = (
        f"A separate BF16 cross-runtime run on `{cuda['device']}` with PyTorch "
        f"`{cuda['torch']}` produced MRR {float(cuda_all['mrr']):.4f}, "
        f"{float(cuda_result['queries_per_second']):.1f} queries/s, "
        f"{float(cuda_result['passages_per_second']):.1f} passages/s, and "
        f"{int(cuda['peak_memory_bytes']) / 1_000_000:.1f} MB peak CUDA allocation. "
        "CUDA throughput is reported separately and is not compared directly with Metal."
    )
    bootstrap_receipt = (
        "A paired 10,000-sample bootstrap estimates calibrated MXFP8 minus BF16 MRR at "
        f"{float(bootstrap['mrr_difference']):+.4f}, with a 95% interval of "
        f"[{float(bootstrap['difference_ci_95_lower']):+.4f}, "
        f"{float(bootstrap['difference_ci_95_upper']):+.4f}]."
    )
    receipt_lines = "\n".join(
        f"- `{name}`: {rows_count:,} rows, SHA-256 `{sha}`"
        for name, (rows_count, sha) in CORPUS_RECEIPTS.items()
    )
    if quantized:
        usage = """```bash
git clone https://github.com/RESMP-DEV/calibrated-code-embeddings
cd calibrated-code-embeddings
uv sync --extra mlx
CODE_EMBEDDING_MODEL_PATH=/path/to/this-model code-embedding-serve --port 1235
```

The service exposes `POST /v1/embeddings`. It runs the bidirectional LFM2.5 body
directly with MLX; LM Studio is not required. Prefix retrieval queries with `query: `
and candidate code with `passage: ` when calling the model directly.
"""
        warning = """## Quantization finding

This is a research artifact, not an automatic recommendation to replace the BF16 model.
Activation calibration is compared with matched native round-to-nearest quantization and
the complete machine-readable receipts are included so mobile and Apple-Silicon users
can evaluate the size, latency, memory, and quality tradeoff themselves.
"""
    else:
        usage = """```python
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

repo = \"RESMP-DEV/{repo_name}\"
tokenizer = AutoTokenizer.from_pretrained(repo, trust_remote_code=True)
model = AutoModel.from_pretrained(repo, trust_remote_code=True, dtype=torch.bfloat16)
texts = [
    \"query: parse a TypeScript AST\",
    \"passage: export function parse(source: string) {{ ... }}\",
]
batch = tokenizer(texts, padding=True, truncation=True, return_tensors=\"pt\")
with torch.no_grad():
    hidden = model(**batch).last_hidden_state.float()
mask = batch[\"attention_mask\"].unsqueeze(-1)
vectors = F.normalize((hidden * mask).sum(1) / mask.sum(1), dim=-1)
```
""".replace("{repo_name}", artifact.name)
        warning = """## Intended use

This BF16 checkpoint is the quality reference and the portable Transformers artifact.
The 230M release is particularly intended to make small-device and iPhone-class
experiments possible; deployment feasibility and power use still depend on the client
runtime and hardware.
"""
    return f"""---
license: other
license_name: lfm1.0
license_link: LICENSE
base_model: {base_model}
pipeline_tag: feature-extraction
library_name: {library_name}
tags:
- code
- embeddings
- feature-extraction
{chr(10).join(f'- {tag.strip()}' for tag in tags.split(','))}
---

# LFM2.5 Encoder {size} Code {variant}

This is a modified RESMP.DEV research release derived from
[`{base_model}`](https://huggingface.co/{base_model}) at revision `{revision}`. It is
not an official Liquid AI release. We removed the masked-language-model head and
contrastively fine-tuned the full bidirectional encoder for multilingual code retrieval.

{warning}
## Held-out retrieval results

All rows use the same untouched 6,995-pair multilingual test set, 1,200-character query
and 4,000-character passage caps, query token cap 512, and passage token cap 2,048.
Higher is better. RTN is a matched quantization control; Nomic and Jina are external
service baselines, not architecture-matched controls.

| Model | MRR | R@1 | R@5 | R@10 | NDCG@10 | Python MRR | TypeScript MRR | Artifact |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
{rows}

{cuda_receipt}

{bootstrap_receipt} A point estimate whose interval crosses zero is not presented as a
quality win.

## Usage

{usage}
## Training and data receipts

Full-backbone symmetric in-batch InfoNCE training used {training_rows:,}
language-balanced pairs selected from the {source_training_rows:,}-row source training
split, two epochs, batch size 32, learning rate 2e-5, temperature 0.05, and seed 17. The
training report records the NVIDIA RTX A6000 runtime and validation history.

{receipt_lines}

The corpus combines pinned CodeSearchNet data with pinned permissively licensed code
repositories. Exact and token 8-gram near-duplicates were removed with test-before-
validation-before-train precedence. See `corpus_receipt.json`, `source_receipt.json`,
`training_report.json`, `quantization_report.json` when present, `benchmarks/`, and
`artifact_manifest.json` for machine-readable evidence.

## License and attribution

The weights retain the LFM Open License v1.0 in `LICENSE`, including its attribution and
commercial-use conditions. `MODIFICATIONS.md` identifies RESMP.DEV's changes. The
[training and quantization workbench](https://github.com/RESMP-DEV/calibrated-code-embeddings)
is separately MIT licensed.

## Citation

```bibtex
@article{{liquidAI2026Encoders,
  author = {{Liquid AI}},
  title = {{LFM2.5-Encoders: Fast at Long Context, Even on CPU}},
  journal = {{Liquid AI Blog}},
  year = {{2026}},
  note = {{www.liquid.ai/blog/lfm2-5-encoders}},
}}
```
"""


def assemble(
    artifacts: Path,
    release_root: Path,
    benchmarks: Path,
    corpus_receipt: Path,
    source_receipt: Path,
) -> list[Path]:
    required = {
        "Nomic v1.5 service": benchmarks / "nomic-v1.5-4k.json",
        "Jina calibrated MXFP4": benchmarks / "jina-code-calibrated-4k.json",
    }
    built = []
    for size in ("230M", "350M"):
        cuda_path = benchmarks / f"lfm25-{size.lower()}-bf16-cuda-4k.json"
        bootstrap_path = (
            benchmarks / f"lfm25-{size.lower()}-gptq-mxfp8-vs-bf16-bootstrap.json"
        )
        model_results = {
            f"LFM2.5 {size} BF16": benchmarks / f"lfm25-{size.lower()}-bf16-4k.json",
            f"LFM2.5 {size} calibrated MXFP4": benchmarks
            / f"lfm25-{size.lower()}-gptq-mxfp4-4k.json",
            f"LFM2.5 {size} RTN MXFP4": benchmarks
            / f"lfm25-{size.lower()}-rtn-mxfp4-4k.json",
            f"LFM2.5 {size} calibrated MXFP8": benchmarks
            / f"lfm25-{size.lower()}-gptq-mxfp8-4k.json",
            f"LFM2.5 {size} RTN MXFP8": benchmarks
            / f"lfm25-{size.lower()}-rtn-mxfp8-4k.json",
        }
        paths = {**model_results, **required}
        copy_paths = [*paths.values(), cuda_path, bootstrap_path]
        missing = [str(path) for path in copy_paths if not path.exists()]
        if missing:
            raise FileNotFoundError("missing final benchmark receipts: " + ", ".join(missing))
        results = [(label, _read(path)) for label, path in paths.items()]
        cuda_result = _read(cuda_path)
        bootstrap = _read(bootstrap_path)
        for variant in ("BF16", "MXFP4-GPTQ", "MXFP8-GPTQ"):
            source_artifact = artifacts / f"LFM2.5-Encoder-{size}-Code-{variant}"
            artifact = stage_artifact(source_artifact, release_root)
            shutil.copy2(corpus_receipt, artifact / "corpus_receipt.json")
            shutil.copy2(source_receipt, artifact / "source_receipt.json")
            destination = artifact / "benchmarks"
            destination.mkdir(exist_ok=True)
            for path in copy_paths:
                shutil.copy2(path, destination / path.name)
            (artifact / "README.md").write_text(
                _card(artifact, size, variant, results, cuda_result, bootstrap),
                encoding="utf-8",
            )
            build_manifest(artifact)
            built.append(artifact)
    return built


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, default=Path("artifacts"))
    parser.add_argument("--release-root", type=Path, required=True)
    parser.add_argument("--benchmarks", type=Path, required=True)
    parser.add_argument("--corpus-receipt", type=Path, required=True)
    parser.add_argument("--source-receipt", type=Path, required=True)
    args = parser.parse_args()
    for artifact in assemble(
        args.artifacts,
        args.release_root,
        args.benchmarks,
        args.corpus_receipt,
        args.source_receipt,
    ):
        print(artifact)


if __name__ == "__main__":
    main()
