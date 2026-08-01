# Publishing contract

The calibration and native-serving code can be published under this repository's MIT
license. The converted weights are derivative of `jinaai/jina-code-embeddings-1.5b` and must
retain its `CC-BY-NC-4.0` license, attribution, upstream revision, and non-commercial terms.
Do not imply that the MIT code license applies to model weights.

A public model repository should be labeled experimental and include:

- the pinned source revision and upstream attribution;
- the exact MXFP4 E2M1/E8M0 format and 32-value group size;
- the calibration corpus and token hashes, without publishing private source text;
- BF16, native RTN, and calibrated results, including regressions;
- the small TypeScript sample caveat;
- direct MLX and OpenAI-compatible server usage;
- the safetensors hash and quantization report.

The current evidence supports “better than native RTN and close to BF16 overall, with a
promising TypeScript result.” It does not support “better than BF16 generally.”

