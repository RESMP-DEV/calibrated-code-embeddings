# Publishing contract

Publish three model repositories per trained backbone:

- the complete contrastively fine-tuned BF16 encoder;
- the activation-calibrated block-GPTQ MXFP4 encoder for native MLX.
- the activation-calibrated block-GPTQ MXFP8 encoder for native MLX.

Native RTN MXFP4 and native RTN MXFP8 are required matched benchmark controls but are not
release artifacts by default. Nomic and the existing calibrated Jina model are external
baselines and must not be described as architecture-matched controls.

Every public repository must contain:

- the original LFM Open License v1.0 and LiquidAI attribution;
- a prominent statement that the files were modified and are not an official LiquidAI
  release;
- the exact base model and revision;
- the corpus receipt and train, validation, test, and calibration hashes;
- training or quantization reports and the final safetensors SHA-256;
- matched held-out results, including regressions and uncertainty;
- direct Transformers or MLX usage matching the artifact type.

Do not claim that calibrated MXFP4 or MXFP8 beats BF16, Nomic, or Jina unless the held-out
receipts support that exact comparison. The repository's MIT license applies to workbench
code, not to LFM-derived weights.
