<!-- openrabbit:review-template v1 -->
# Review rules for RESMP-DEV/calibrated-code-embeddings

## What matters

- Review RESMP-DEV/calibrated-code-embeddings as the source of truth for training code retrieval encoders and producing calibrated native MLX MXFP4 artifacts.
- Pinned upstream BF16 checkpoints and fine-tuned BF16 artifacts are immutable controls.
- Calibration, validation and test clusters stay disjoint; split only after deduplication, with test-before-validation-before-train precedence.
- Every claim needs matched BF16, native RTN MXFP4, and calibrated MXFP4 controls.
- Receipts preserve source provenance, model revision, configuration and artifact hashes.
- Native serving is direct MLX inference behind an OpenAI-compatible local HTTP API; LM Studio is not a runtime dependency.
- The production semantic-index embedding provider is not replaced until the held-out retrieval gate passes.

## Blocking

- A change that imports or relabels third-party quantized weights.
- A change to the splitter or deduplication that lets calibration, validation and test clusters overlap, or that splits before deduplication.
- A change to a pinned revision in `sources/repos.json` or the CodeSearchNet pin in `multisource.py` without matching provenance receipts.
- A change to `code-embedding-serve` that adds LM Studio as a runtime dependency or bypasses direct MLX inference.
- A change that replaces the production semantic-index embedding provider without a held-out retrieval gate result in the PR body.

## Accepted

- Do not flag the absence of LM Studio; `AGENTS.md` defines native serving as direct MLX inference behind an OpenAI-compatible local HTTP API.

## Severity calibration

- **critical:** Data loss, a credential or private data leaking, a guard bypassed.
- **high:** A contract the repository depends on is broken.
- **medium:** A real gap that does not break the contract: a missing test, a missing co-change.
- **low:** Clarity and maintainability with no behavioral defect.

## Verification

- `uv sync --extra dev` passes on the change, with its exit code in the PR body.
- The README names no test command; the PR body records the exact test command run and its exit code.
