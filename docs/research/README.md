# Indonesian Pocket TTS Research Papers

This directory preserves the primary papers used to assess and plan an independent Indonesian
Pocket TTS training effort.

## Papers

### Continuous Audio Language Models

- Local file: [`2509.06926v3.pdf`](2509.06926v3.pdf)
- Source: <https://arxiv.org/abs/2509.06926>
- SHA-256: `083e95934f336b816b1878b0445d297456a137c416ab421db0cd7249694a4350`
- Relevance: defines the CALM architecture, Flow Matching and Lagrangian Self-Distillation training
  approach, 24-layer TTS teacher, 6-layer Pocket TTS distillation, and 88,000-hour public-dataset
  training mixture.

### LEMAS

- Local file: [`2601.04233v1.pdf`](2601.04233v1.pdf)
- Source: <https://arxiv.org/abs/2601.04233>
- SHA-256: `3a88847f79953c5baef5ea7bee6e2ea35d613f22e7cf69c3fb28c29faa337572`
- Relevance: documents the 11,246.27-hour Indonesian LEMAS subset, its word-level alignments,
  filtering pipeline, source composition, and multilingual TTS experiments.

## Training Plan

The resulting architecture assessment, dataset findings, success definitions, and experiment gates
are documented in
[`../indonesian-training-experiment-plan.md`](../indonesian-training-experiment-plan.md).
