"""Task-aware dynamic quantization and DWQ for bidirectional retrieval encoders.

This ports the algorithmic contract of MLX-LM's ``dynamic_quant`` and DWQ to
CUDA while replacing causal vocabulary-logit KL with symmetric query/passage
similarity-logit KL.  The output is a content-addressable calibration checkpoint;
packing it into a public MLX artifact is deliberately a separate, testable step.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from collections import Counter
from pathlib import Path

from .cuda_compat import require_pascal_cuda
from .train import PASSAGE_PREFIX, QUERY_PREFIX, load_rows, mean_pool, tokenize


def affine_quantize(weight, bits: int, group_size: int, torch):
    """Return affine codes, scales, biases, and dequantized weights by input group."""
    if weight.shape[-1] % group_size:
        raise ValueError(f"input width {weight.shape[-1]} is not divisible by {group_size}")
    groups = weight.float().reshape(weight.shape[0], -1, group_size)
    lower = groups.amin(dim=-1, keepdim=True)
    upper = groups.amax(dim=-1, keepdim=True)
    levels = (1 << bits) - 1
    scales = ((upper - lower) / levels).clamp_min(torch.finfo(torch.float32).eps)
    codes = torch.round((groups - lower) / scales).clamp(0, levels).to(torch.uint8)
    restored = (codes.float() * scales + lower).reshape_as(weight)
    return codes, scales, lower, restored


def mxfp_quantize(weight, mode: str, group_size: int, torch):
    """Return native-MX logical codes, E8M0 scales, and dequantized weights."""
    if group_size != 32:
        raise ValueError("native MXFP4/MXFP8 requires group size 32")
    groups = weight.float().reshape(weight.shape[0], -1, group_size)
    if mode == "mxfp4":
        maximum = 6.0
        lut = torch.tensor(
            [0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6],
            device=weight.device,
        )
    elif mode == "mxfp8":
        maximum = 448.0
        lut = None
    else:
        raise ValueError(f"unsupported MX mode: {mode}")
    max_abs = groups.abs().amax(dim=-1, keepdim=True)
    safe = torch.where(max_abs == 0, torch.full_like(max_abs, maximum), max_abs)
    exponents = torch.round(torch.log2(safe / maximum)).clamp(-127, 127)
    exponents = torch.where(max_abs == 0, torch.zeros_like(exponents), exponents)
    scales = torch.pow(2.0, exponents)
    normalized = groups / scales
    if mode == "mxfp8":
        codes = normalized.clamp(-maximum, maximum).to(torch.float8_e4m3fn).view(torch.uint8)
        restored_groups = codes.view(torch.float8_e4m3fn).float() * scales
    else:
        absolute = normalized.abs()
        magnitude = torch.where(
            absolute > 5,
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
        codes = magnitude | ((normalized < 0).to(torch.uint8) * 8)
        restored_groups = lut[codes.long()] * scales
    scale_bytes = (exponents + 127).to(torch.uint8)
    return codes, scale_bytes, exponents, restored_groups.reshape_as(weight)


def quantize_for_mode(weight, mode: str, bits: int, group_size: int, torch):
    if mode == "affine":
        return affine_quantize(weight, bits, group_size, torch)
    return mxfp_quantize(weight, mode, group_size, torch)


def choose_high_precision_layers(
    layers: list[dict[str, object]], target_bpw: float, low_bits: int, high_bits: int
) -> set[str]:
    """Greedily spend the mixed-precision bit budget on the most sensitive weights."""
    total = sum(int(layer["parameters"]) for layer in layers)
    if not total:
        return set()
    budget = max(0.0, min(float(total * (high_bits - low_bits)), total * (target_bpw-low_bits)))
    selected: set[str] = set()
    spent = 0
    for layer in sorted(layers, key=lambda item: float(item["sensitivity"]), reverse=True):
        cost = int(layer["parameters"]) * (high_bits - low_bits)
        if spent + cost <= budget or not selected:
            selected.add(str(layer["path"]))
            spent += cost
    return selected


def _pair_logits(model, tokenizer, rows, args, torch, *, grad: bool):
    query = tokenize(
        [QUERY_PREFIX + str(row["query"]) for row in rows],
        tokenizer,
        args.query_length,
        torch.device("cuda"),
    )
    passage = tokenize(
        [PASSAGE_PREFIX + str(row["passage"]) for row in rows],
        tokenizer,
        args.passage_length,
        torch.device("cuda"),
    )
    context = torch.enable_grad() if grad else torch.no_grad()
    with context, torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        query_hidden = model(**query).last_hidden_state
        passage_hidden = model(**passage).last_hidden_state
        query_vectors = mean_pool(query_hidden, query["attention_mask"], torch)
        passage_vectors = mean_pool(passage_hidden, passage["attention_mask"], torch)
        return query_vectors @ passage_vectors.T


def _symmetric_kl(student, teacher, temperature, torch):
    import torch.nn.functional as F

    scale = 1.0 / temperature
    student_logp = F.log_softmax(student.double() * scale, dim=-1)
    teacher_logp = F.log_softmax(teacher.double() * scale, dim=-1)
    forward = (teacher_logp.exp() * (teacher_logp - student_logp)).sum(dim=-1).mean()
    student_logp_t = F.log_softmax(student.T.double() * scale, dim=-1)
    teacher_logp_t = F.log_softmax(teacher.T.double() * scale, dim=-1)
    reverse = (
        teacher_logp_t.exp() * (teacher_logp_t - student_logp_t)
    ).sum(dim=-1).mean()
    return (forward + reverse) * (temperature**2) / 2


def _batches(rows, batch_size: int, seed: int):
    order = list(range(len(rows)))
    random.Random(seed).shuffle(order)
    for start in range(0, len(order), batch_size):
        indices = order[start : start + batch_size]
        if len(indices) == batch_size:
            yield [rows[index] for index in indices]


def _quantizable(model, group_size, torch):
    return {
        name: module
        for name, module in model.named_modules()
        if isinstance(module, torch.nn.Linear) and module.weight.shape[-1] % group_size == 0
    }


def estimate_sensitivities(teacher, student, tokenizer, rows, args, torch):
    """MLX dynamic_quant gradient-alignment sensitivity with retrieval logits."""
    teacher.eval()
    student.eval()
    teacher_layers = _quantizable(teacher, args.group_size, torch)
    student_layers = _quantizable(student, args.group_size, torch)
    for parameter in student.parameters():
        parameter.requires_grad_(False)
    low_weights = {}
    high_weights = {}
    for name, module in student_layers.items():
        original = teacher_layers[name].weight.detach()
        *_, low = quantize_for_mode(
            original, args.low_mode, args.low_bits, args.group_size, torch
        )
        *_, high = quantize_for_mode(
            original, args.high_mode, args.high_bits, args.group_size, torch
        )
        module.weight.data.copy_(low.to(module.weight.dtype))
        module.weight.requires_grad_(True)
        low_weights[name] = low
        high_weights[name] = high

    batch_count = 0
    for batch in _batches(rows, args.batch_size, args.seed):
        targets = _pair_logits(teacher, tokenizer, batch, args, torch, grad=False)
        logits = _pair_logits(student, tokenizer, batch, args, torch, grad=True)
        _symmetric_kl(logits, targets, args.temperature, torch).backward()
        batch_count += 1
    if not batch_count:
        raise ValueError("sensitivity calibration produced no complete batches")

    receipt = []
    for name, module in student_layers.items():
        gradient = module.weight.grad.float() / batch_count
        delta = low_weights[name] - high_weights[name]
        parameters = module.weight.numel()
        receipt.append(
            {
                "path": name,
                "parameters": parameters,
                "sensitivity": float((gradient * delta).sum().item() / (parameters / 1e6)),
            }
        )
    return receipt


class _DWQLinear:
    @staticmethod
    def build(linear, mode, bits, group_size, torch):
        class DWQLinear(torch.nn.Module):
            def __init__(self):
                super().__init__()
                codes, scales, biases, _ = quantize_for_mode(
                    linear.weight.detach(), mode, bits, group_size, torch
                )
                self.register_buffer("codes", codes)
                if mode == "affine":
                    self.scales = torch.nn.Parameter(scales)
                    self.biases = torch.nn.Parameter(biases)
                else:
                    self.log2_scales = torch.nn.Parameter(biases.float())
                if linear.bias is None:
                    self.register_buffer("linear_bias", None)
                else:
                    self.register_buffer("linear_bias", linear.bias.detach().clone())
                self.shape = tuple(linear.weight.shape)

            def forward(self, inputs):
                if mode == "affine":
                    groups = self.codes.float() * self.scales + self.biases
                else:
                    # Learn scale corrections continuously. Export projects these
                    # values to legal E8M0 exponents before quality acceptance.
                    scale = torch.pow(2.0, self.log2_scales)
                    if mode == "mxfp8":
                        values = self.codes.view(torch.float8_e4m3fn).float()
                    else:
                        lut = torch.tensor(
                            [0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6],
                            device=self.codes.device,
                        )
                        values = lut[self.codes.long()]
                    groups = values * scale
                weight = groups.reshape(self.shape)
                return torch.nn.functional.linear(
                    inputs, weight.to(inputs.dtype), self.linear_bias
                )

        return DWQLinear()


def _replace_module(root, path: str, replacement) -> None:
    parent = root
    parts = path.split(".")
    for part in parts[:-1]:
        parent = getattr(parent, part)
    setattr(parent, parts[-1], replacement)


def build_dwq_student(model, precision, args, torch):
    for name, module in list(_quantizable(model, args.group_size, torch).items()):
        bits = args.high_bits if name in precision else args.low_bits
        mode = args.high_mode if name in precision else args.low_mode
        _replace_module(
            model, name, _DWQLinear.build(module, mode, bits, args.group_size, torch)
        )
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(
            name.endswith(".scales")
            or name.endswith(".biases")
            or name.endswith(".log2_scales")
        )
    return model


def save_checkpoint(student, output: Path, report: dict[str, object], torch) -> None:
    output.mkdir(parents=True)
    tensors = {}
    for name, module in student.named_modules():
        if not hasattr(module, "codes"):
            continue
        tensors[f"{name}.codes"] = module.codes.detach().cpu().contiguous()
        if hasattr(module, "log2_scales"):
            projected = module.log2_scales.detach().round().clamp(-127, 127)
            tensors[f"{name}.scales"] = (projected + 127).to(torch.uint8).cpu().contiguous()
        else:
            tensors[f"{name}.scales"] = module.scales.detach().cpu().contiguous()
            tensors[f"{name}.biases"] = module.biases.detach().cpu().contiguous()
    from safetensors.torch import save_file

    save_file(tensors, output / "dwq_state.safetensors")
    (output / "dynamic_dwq_report.json").write_text(json.dumps(report, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--query-length", type=int, default=96)
    parser.add_argument("--passage-length", type=int, default=384)
    parser.add_argument("--low-bits", type=int, default=4)
    parser.add_argument("--high-bits", type=int, default=8)
    parser.add_argument("--low-mode", choices=("affine", "mxfp4", "mxfp8"), default="mxfp4")
    parser.add_argument("--high-mode", choices=("affine", "mxfp4", "mxfp8"), default="mxfp8")
    parser.add_argument("--group-size", type=int, default=32)
    parser.add_argument("--target-bpw", type=float, default=5.0)
    parser.add_argument("--temperature", type=float, default=2.0)
    parser.add_argument("--learning-rate", type=float, default=1e-6)
    parser.add_argument("--dwq-steps", type=int, default=128)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()

    import copy

    import torch
    from transformers import AutoModel, AutoTokenizer

    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    cuda_environment = require_pascal_cuda(
        torch, workload="dynamic DWQ training", require_bf16=True
    )
    torch.manual_seed(args.seed)
    source = Path(args.model).expanduser().resolve()
    rows = load_rows(args.corpus, args.samples)
    tokenizer = AutoTokenizer.from_pretrained(source, trust_remote_code=True)
    teacher = AutoModel.from_pretrained(
        source, trust_remote_code=True, dtype=torch.bfloat16, attn_implementation="sdpa"
    ).cuda().eval()
    sensitivity_student = copy.deepcopy(teacher)
    started = time.perf_counter()
    sensitivities = estimate_sensitivities(
        teacher, sensitivity_student, tokenizer, rows, args, torch
    )
    high_precision = choose_high_precision_layers(
        sensitivities, args.target_bpw, args.low_bits, args.high_bits
    )
    del sensitivity_student
    torch.cuda.empty_cache()
    student = build_dwq_student(copy.deepcopy(teacher), high_precision, args, torch)
    optimizer = torch.optim.AdamW(
        [parameter for parameter in student.parameters() if parameter.requires_grad],
        lr=args.learning_rate,
        weight_decay=0.0,
    )
    losses = []
    student.train()
    train_batches = list(_batches(rows, args.batch_size, args.seed + 1))
    validation_batches = train_batches[: min(4, len(train_batches))]

    def validation_loss():
        values = []
        for validation_batch in validation_batches:
            targets = _pair_logits(teacher, tokenizer, validation_batch, args, torch, grad=False)
            logits = _pair_logits(student, tokenizer, validation_batch, args, torch, grad=False)
            values.append(float(_symmetric_kl(logits, targets, args.temperature, torch).item()))
        return sum(values) / len(values)

    initial_validation_kl = validation_loss()
    best_validation_kl = initial_validation_kl
    best_step = 0
    best_parameters = {
        name: parameter.detach().clone()
        for name, parameter in student.named_parameters()
        if parameter.requires_grad
    }
    validation_history = [{"step": 0, "retrieval_kl": initial_validation_kl}]
    for step in range(args.dwq_steps):
        batch_pool = train_batches[len(validation_batches) :] or train_batches
        batch = batch_pool[step % len(batch_pool)]
        targets = _pair_logits(teacher, tokenizer, batch, args, torch, grad=False)
        logits = _pair_logits(student, tokenizer, batch, args, torch, grad=True)
        loss = _symmetric_kl(logits, targets, args.temperature, torch)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.item()))
        if (step + 1) % 10 == 0 or step == 0:
            print(json.dumps({"step": step + 1, "retrieval_kl": losses[-1]}), flush=True)

        if (step + 1) % 10 == 0 or step + 1 == args.dwq_steps:
            current_validation_kl = validation_loss()
            validation_history.append(
                {"step": step + 1, "retrieval_kl": current_validation_kl}
            )
            if current_validation_kl < best_validation_kl:
                best_validation_kl = current_validation_kl
                best_step = step + 1
                best_parameters = {
                    name: parameter.detach().clone()
                    for name, parameter in student.named_parameters()
                    if parameter.requires_grad
                }

    for name, parameter in student.named_parameters():
        if name in best_parameters:
            parameter.data.copy_(best_parameters[name])
    selected_validation_kl = validation_loss()
    for module in student.modules():
        if hasattr(module, "log2_scales"):
            module.log2_scales.data.round_().clamp_(-127, 127)
    projected_validation_kl = validation_loss()

    total_parameters = sum(int(item["parameters"]) for item in sensitivities)
    high_parameters = sum(
        int(item["parameters"])
        for item in sensitivities
        if str(item["path"]) in high_precision
    )
    achieved_bpw = (
        args.low_bits * (total_parameters - high_parameters)
        + args.high_bits * high_parameters
    ) / total_parameters
    report = {
        "schema_version": 1,
        "algorithm": "retrieval_dynamic_quant_then_dwq",
        "source_model": str(source),
        "corpus_sha256": hashlib.sha256(args.corpus.read_bytes()).hexdigest(),
        "public_data_only": True,
        "language_counts": dict(sorted(Counter(str(row["language"]) for row in rows).items())),
        "configuration": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        "achieved_weight_bpw": achieved_bpw,
        "high_precision_layers": sorted(high_precision),
        "initial_validation_retrieval_kl": initial_validation_kl,
        "selected_validation_retrieval_kl": selected_validation_kl,
        "projected_validation_retrieval_kl": projected_validation_kl,
        "best_dwq_step": best_step,
        "validation_history": validation_history,
        "initial_training_retrieval_kl": losses[0],
        "final_training_retrieval_kl": losses[-1],
        "elapsed_seconds": time.perf_counter() - started,
        "cuda": {
            "device": torch.cuda.get_device_name(),
            "torch": torch.__version__,
            "peak_memory_bytes": torch.cuda.max_memory_allocated(),
            "compatibility": cuda_environment,
        },
        "sensitivities": sensitivities,
    }
    save_checkpoint(student, args.output, report, torch)
    summary = {key: value for key, value in report.items() if key != "sensitivities"}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
