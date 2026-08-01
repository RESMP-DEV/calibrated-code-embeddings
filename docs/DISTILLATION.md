# Code-retrieval distillation plan

The first-generation LFM students were trained with symmetric in-batch InfoNCE only.
The next experiment transfers a strong teacher's retrieval geometry while retaining the
same language-balanced supervised objective.

## Teacher gate

Primary candidate:

- `Qwen/Qwen3-Embedding-8B`
- pinned revision: `1d8ad4ca9b3dd8059ad90a75d4983776a23d44af`
- license: Apache-2.0
- maximum embedding dimension: 4096

Cost control:

- `Qwen/Qwen3-Embedding-4B`
- pinned revision: `5cf2132abc99cad020ac570b19d031efec650f2b`
- license: Apache-2.0

Cross-encoder ranking teacher:

- `Qwen/Qwen3-Reranker-8B`
- pinned revision: `77d193c791ed757ca307ee72715aa132723da912`
- license: Apache-2.0

Its 4B cost control is pinned at revision
`22e683669bc0f0bd69640a1354a6d0aebcfeede5`.

Both teachers must first run the 5,319-pair validation split with the same input caps and
candidate pool. The 4B teacher is used for bulk target generation only if its matched
validation result is effectively tied with 8B; otherwise 8B remains the teacher. The
frozen 6,995-pair test split remains untouched until the teacher and final student
candidate are selected. The existing calibrated Jina 1.5B result is an evaluation
control, not a distillation source.

## Training targets

For each language-balanced training query, construct a candidate set containing its
positive, in-batch examples, and hard negatives mined by the teacher. Cache teacher
embeddings and logits under a content-addressed receipt so CUDA training never silently
changes targets.

The teacher similarity logits are
`z_ij = cosine(query_i, passage_j) / teacher_temperature`. Cache the unrounded logits,
not only embeddings or top-k labels. The student loss combines:

1. the existing symmetric supervised InfoNCE loss;
2. bidirectional KL divergence between temperature-scaled teacher and student similarity
   distributions, including the standard temperature-squared scale factor;
3. KL and pairwise-margin supervision from Qwen3-Reranker relevance logits on the mined
   candidate sets; and
4. optional embedding regression through a learned 1024-to-4096 projection, treated as
   an ablation rather than a required objective.

Ranking distillation is the primary signal because it does not require the teacher and
student embedding spaces to share a dimension or orientation. Distillation temperature
and loss weights are selected on validation only. The frozen test set remains untouched
until a final candidate is chosen.

`code-embedding-distillation-targets` implements this contract. It writes the full
float32 query-to-passage similarity-logit matrix, row identities, teacher embeddings,
hard-negative indices, and raw Qwen reranker `yes - no` logit differences into a
content-addressed directory. Every binary is SHA-256-bound by `receipt.json`. Training
refuses a cache whose corpus hash, row order, or file hashes differ and uses
hard-negative-aware batches so the sparse cross-encoder logits are actually present in
the student listwise KL objective.

```bash
code-embedding-distillation-targets \
  --train corpus/train.jsonl \
  --output-root targets

code-embedding-train \
  --model LiquidAI/LFM2.5-Encoder-350M \
  --revision b886781f7c6f10ca9b7096e21b83e30a073c2f39 \
  --train corpus/train.jsonl \
  --validation corpus/validation.jsonl \
  --distillation-targets targets/<receipt-identity> \
  --output models/LFM2.5-Encoder-350M-Code-Distilled-BF16
```

## Acceptance

- compare both 230M and 350M students with matched seeds and training rows;
- report overall and per-language MRR, recall, NDCG, and paired bootstrap intervals;
- retain general Python and TypeScript slices plus the full multilingual code mix;
- benchmark BF16 before any calibrated MXFP8/MXFP4 conversion;
- publish a distilled artifact only if its license, teacher revision, target-cache hash,
  and complete benchmark receipt are present.
