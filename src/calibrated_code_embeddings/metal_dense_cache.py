"""Opt-in calibrated dense-weight cache for the LFM2.5 Metal runtime."""

from __future__ import annotations


def install_calibrated_dense_cache(model, *, dtype_name: str = "bfloat16") -> int:
    """Expand native MX linears once and route them through dense Metal GEMM.

    The model artifact remains calibrated MXFP4/MXFP8 on disk. This trades
    resident memory for throughput by caching the exact decoded weights.
    """
    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_flatten, tree_unflatten

    dtypes = {"bfloat16": mx.bfloat16, "float16": mx.float16}
    try:
        dtype = dtypes[dtype_name]
    except KeyError as error:
        raise ValueError(f"unsupported dense cache dtype: {dtype_name}") from error

    replacements = []
    for path, module in tree_flatten(
        model.leaf_modules(), is_leaf=nn.Module.is_module
    ):
        if not isinstance(module, nn.QuantizedLinear):
            continue
        output_dims = int(module.scales.shape[0])
        input_dims = int(module.scales.shape[1]) * int(module.group_size)
        bias = getattr(module, "bias", None)
        dense = nn.Linear(input_dims, output_dims, bias=bias is not None)
        arguments = [module.weight, module.scales]
        if hasattr(module, "biases"):
            arguments.append(module.biases)
        dense.weight = mx.dequantize(
            *arguments,
            group_size=module.group_size,
            bits=module.bits,
            mode=module.mode,
            dtype=dtype,
        )
        if bias is not None:
            dense.bias = bias.astype(dtype)
        replacements.append((path, dense))

    model.update_modules(tree_unflatten(replacements))
    mx.eval(model.parameters())
    return len(replacements)
