# Modifications by RESMP.DEV

This is a derivative of the identified LiquidAI LFM2.5 Encoder checkpoint, not an
official LiquidAI release. RESMP.DEV removed the masked-language-model head and
contrastively fine-tuned the complete encoder body for code retrieval using the procedure
and corpus hashes in `training_report.json`. The resulting weights are stored in BF16.
