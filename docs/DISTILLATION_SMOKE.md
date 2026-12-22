# Qwen logit-distillation CUDA smoke

This receipt proves the implementation path, not retrieval quality. On 2026-08-01, a
bounded eight-row run completed on an NVIDIA RTX A6000 with PyTorch 2.13.0+cu130. The
Prime Intellect compute charge was $0.05 and the pod was terminated after the receipts
were copied back to the authoritative machine.

This is a historical receipt only. CUDA 13 is prohibited for all new runs; the
current shared lock is CUDA 12.6 and must retain `sm_60` for P100 compatibility.

The run used the pinned Apache-2.0 teachers from `DISTILLATION.md` and produced:

- a float32 8 x 8 Qwen similarity-logit matrix with finite values from 6.4389 to 15.5053;
- four candidates per query and raw reranker `yes - no` logits from -6.0 to 5.4375;
- a content-addressed target identity of
  `3f42a654aa4f07d8064447216fefbc6d8b310492e2a7ecb257432153168483de`;
- target receipt SHA-256
  `d3cd43a8b0c32b44318fc6bcb86f0744b3e814d8d79bb9bea7c789f1f87b6b96`;
- a real 350M student optimizer run whose mean loss components were InfoNCE 2.6187,
  similarity KL 1.1533, and reranker KL 0.5634.

The smoke used the first eight corpus rows and abbreviated sequence caps. Its validation
MRR is therefore not a benchmark and must not be compared with the frozen held-out
results. Full target generation, validation-only hyperparameter selection, and matched
230M/350M training remain separate experiments.
