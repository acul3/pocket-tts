# Indonesian Pocket TTS Training Experiment Plan

Status: working specification for an independent training effort

This document turns the current Pocket TTS findings into a stage-gated plan for training and
evaluating an Indonesian model. It is intended to be updated as experiments produce evidence.

The plan assumes:

- access to the LEMAS Indonesian training subset described in arXiv:2601.04233v1: 11,246.27
  hours, 11,659,550 utterances, and word-level timestamps with confidence scores;
- no access to Kyutai's internal trainer, private checkpoints, optimizer states, data pipeline, or
  evaluation implementation;
- use of only public code, public model weights, the CALM paper, public maintainer comments, and
  independently developed training infrastructure;
- a final goal of a small, streaming, CPU-capable model rather than only a high-quality GPU model.

All metric thresholds in this document are initial decision thresholds. Absolute intelligibility
metrics depend heavily on the Indonesian ASR evaluator and test-set difficulty. Calibrate the
thresholds on real Indonesian speech and existing TTS systems before treating them as final.

## 1. Executive Decision

The recommended path is:

1. Audit LEMAS, quality, and source/session recoverability before treating its hours as
   trainable TTS hours.
2. Build quality tiers and Pocket-compatible prompt/target examples from the short LEMAS clips.
3. Build and validate an independent Pocket-compatible training and evaluation pipeline.
4. Evaluate the released VAE components on Indonesian before changing them.
5. Adapt a public 24-layer teacher into an Indonesian-focused teacher.
6. Distill the teacher into a 6-layer Pocket TTS student.
7. Package the student in the existing inference repository.

Do not begin with full-scale training of the released 6-layer student. It is useful for early
pipeline validation, but the released Pocket TTS model is the result of latent distillation from a
stronger 24-layer teacher. A teacher-first workflow gives the best chance of high intelligibility,
naturalness, and voice cloning while preserving the small deployment model.

The highest-risk parts are independently reconstructing the trainer and converting LEMAS into
leakage-safe, prompt-compatible training examples. Full-scale training must remain blocked until
both the clean-room trainer and LEMAS data gates pass.

### 1.1 Direct answer: do not train the whole system from scratch first

The recommended first production path is **not** full training from random initialization.

- Build the missing training, data, and evaluation infrastructure independently.
- Start the Indonesian teacher from the best passing public 24-layer Pocket-compatible checkpoint.
- Replace or remap the text tokenizer and embeddings, then adapt the FlowLM and any VAE-side
  components that fail Indonesian evaluation.
- Keep a scratch-initialized teacher as an equal-exposure research control, not the default
  full-scale run.
- Distill the successful 24-layer Indonesian teacher into the 6-layer deployment model.

Full scratch training becomes justified only if public initialization causes persistent language
transfer problems, no public VAE bundle passes Indonesian reconstruction, or controlled pilots show
scratch training clearly wins at equal audio exposure.

| Part | Start from scratch? | Recommended action |
| --- | --- | --- |
| Training/data/evaluation code | Yes | Independently implement and validate because the public repo is inference-only |
| Indonesian normalizer/tokenizer | Yes | Train an Indonesian-focused tokenizer and remap compatible public embeddings where safe |
| 24-layer teacher weights | No, initially | Adapt the best passing public 24-layer checkpoint |
| VAE/codec | No, initially | Freeze the best public bundle unless Indonesian reconstruction tests fail |
| 6-layer student | Distillation stage | Train it to match the successful teacher; test initialization choices in a controlled pilot |

### 1.2 LEMAS Indonesian assessment

LEMAS Indonesian is a strong **raw pretraining pool**, but it is not immediately a high-quality
Pocket TTS corpus.

| Property | Confirmed LEMAS Indonesian value | Consequence for Pocket training |
| --- | --- | --- |
| Train scale | 11,246.27 hours; 11,659,550 utterances | More than enough raw scale for adaptation experiments |
| Average clip | 3.472 seconds; 7.373 words | Too short to assume the paper's 60-second sampling recipe or useful same-clip prompt/target cuts |
| Sources | GigaSpeech2 and YODAS; non-Chinese/English data is mainly YODAS | Expect web audio, variable captions, noise, and domain imbalance |
| Audio | MP3, original sampling rate preserved | Decode once, resample to 24 kHz mono, audit compression and sample-rate effects |
| Alignment | Word timestamps and confidence scores from multilingual forced alignment | Valuable starting point, but not a final truth |
| Train filtering | Source-specific mean alignment threshold only 0.2-0.5; duration 0.5-30 seconds | Far too permissive for the highest-quality TTS tier |
| Public fields | `key`, `audio`, `dur`, `txt`, and `align`; no declared speaker/source/session field | Split leakage and same-speaker prompt construction cannot be assumed solved |
| LEMAS eval | 500 utterances, 47.20 minutes, mean alignment confidence above 0.9 | Useful comparability set, but too small and insufficiently audited as the final release test |

The first four downloaded Indonesian manifest examples already show the range of concern: durations
from 1.72 to 9.68 seconds and individual word scores as low as 0.298. This is expected for a
large-scale automatically processed corpus and is why quality-tiering is mandatory.

The LEMAS paper reports Indonesian WER of 7.05 without its prosody objective and 6.38 with it, plus
speaker-similarity scores of 0.550 and 0.534 respectively. Treat these as external reference points,
not Pocket success thresholds: the architecture, evaluator, prompts, and test conditions differ,
and the paper does not report Indonesian subjective listening evaluation.

### 1.3 LEMAS-specific blockers

1. **Speaker and source identity:** the public LEMAS manifest schema does not expose speaker,
   recording, session, or upstream-source fields. These are needed for leakage-safe splits and
   reliable voice-prompt pairing.
2. **Short clips:** the mean 3.472-second clip cannot provide both a useful voice prompt and a useful
   target in many same-utterance word cuts. The project must recover/construct longer same-speaker
   examples or prove an alternative prompt strategy.
3. **Automatic transcripts and alignments:** provided alignments reduce preprocessing effort, but
   low source-specific retention thresholds mean the full set must be re-scored and filtered.

Do not launch full-data teacher training until all three blockers have a documented resolution.

### 1.4 Public-data precedent from Pocket TTS

Pocket TTS itself was trained using public datasets. The CALM paper names an 88,000-hour mixture of
AMI, Earnings22, GigaSpeech, SPGISpeech, TED-LIUM, VoxPopuli, LibriHeavy, and Emilia.

This is strong evidence that using public LEMAS data for Indonesian is consistent with the Pocket
approach. However, Kyutai did not release the exact selected-utterance manifest, source weights,
on-the-fly preprocessing, transcript cleaning, alignment filters, or quality thresholds. LEMAS also
has a different short-clip distribution and lacks public speaker/session fields.

Therefore, the recommendation is not to avoid LEMAS. It is to use LEMAS aggressively for research
and adaptation while independently reconstructing the missing data pipeline and measuring how much
of the raw pool is suitable for each training stage.

## 2. Definition of Final Success

The project is successful only when all four dimensions below pass. A low ASR error rate alone is
not sufficient.

### 2.1 Model quality

| Requirement | Minimum release gate | Target |
| --- | --- | --- |
| Indonesian intelligibility | No statistically significant regression against the strongest Indonesian baseline on normalized CER | At least 10% relative CER improvement |
| Human naturalness | Not significantly worse than the strongest baseline | Greater than 55% pairwise preference |
| Speaker similarity | Not significantly worse than the strongest voice-cloning baseline | Greater than 55% pairwise preference |
| Long-form stability | Less than 1% severe failures across the long-form suite | No severe failures |
| Text coverage | Pass all critical normalization categories | Pass critical and extended categories |

Severe failures include skipped clauses, repeated phrases, unintelligible speech, abrupt truncation,
runaway generation, major language switching, or a clearly incorrect voice.

### 2.2 Deployment performance

Measure deployment performance on named, fixed machines. At minimum, include one recent Apple
Silicon laptop and one x86 laptop CPU.

| Requirement | Minimum release gate | Target |
| --- | --- | --- |
| Streaming | First audio is produced before complete utterance generation | Preserves current streaming behavior |
| Real-time speed | Faster than real time on both target CPUs | At least 3x real time on both target CPUs |
| Time to first audio | Less than 500 ms | Less than 250 ms |
| Generation model size | No larger than the released 6-layer language model class | Approximately 100M total parameters including decoder |
| Memory | Fits comfortably on an 8 GB machine | No regression from comparable released Pocket model |

### 2.3 Reproducibility

- Training can resume from a checkpoint without metric discontinuity.
- A second run with the same configuration follows the same loss and evaluation trajectory within
  an agreed tolerance.
- Every released checkpoint is linked to immutable data, code, tokenizer, configuration, and
  evaluation versions.
- The final model can be loaded by a local YAML config through the existing inference API.

## 3. Confirmed Architecture Findings

### 3.1 Runtime architecture

Pocket TTS uses four main components:

1. A Mimi-derived VAE encoder converts an audio prompt into continuous audio representations.
2. A SentencePiece tokenizer and embedding table encode text.
3. FlowLM autoregressively generates one continuous latent frame at a time.
4. A Mimi-derived decoder converts generated latents into waveform audio.

The released configuration uses:

- 24 kHz mono audio;
- a 12.5 Hz latent frame rate, or one latent every 80 ms;
- a 32-dimensional inner audio latent;
- a 4,000-token SentencePiece vocabulary;
- a 6-block LSD sampling MLP with width 512;
- a 1,024-dimensional causal Transformer with 16 attention heads;
- either 6 Transformer layers for small deployment models or 24 layers for teacher/preview models.

Relevant inference implementation:

- `pocket_tts/models/mimi.py`
- `pocket_tts/models/flow_lm.py`
- `pocket_tts/models/tts_model.py`
- `pocket_tts/conditioners/text.py`
- `pocket_tts/modules/mlp.py`

### 3.2 Paper training recipe

The CALM paper describes the TTS teacher as:

- approximately 313M parameters;
- 24 Transformer layers;
- model dimension 1,024;
- feed-forward dimension 4,096;
- 16 attention heads;
- a 10M-parameter, 6-layer LSD sampling head;
- AdamW with `beta1=0.9`, `beta2=0.95`;
- cosine learning-rate schedule;
- learning rate `1e-4`;
- batch size 128;
- 60-second audio samples;
- head batch multiplier 8;
- 400,000 steps on 8 H100 GPUs;
- trained from scratch on a mixture totaling 88,000 hours.

The paper reports that LSD is trained with Flow Matching on 75% of a batch and the LSD objective
on the remaining 25%.

Pocket TTS is then produced by latent distillation:

- teacher: 24-layer TTS model with latent CFG coefficient 1.5;
- student: 6-layer backbone;
- objective: L2 distance between student backbone representations and CFG-guided teacher
  representations;
- sampling MLP: copied from the teacher rather than retrained from scratch.

### 3.3 Publicly described voice prompt construction

Kyutai publicly described the training-time voice-prompt construction:

1. Align transcript and audio using dynamic time warping.
2. Randomly choose a cut between two words.
3. Use audio before the cut as the audio prompt.
4. Use the sequence after the cut as the training target.

At inference, audio-prompt latents are projected into the FlowLM dimension and prepended as a
dedicated audio prefix. The reference transcript is not required as an inference prefix.

### 3.4 VAE observations

The paper's speech VAE:

- uses a Mimi-inspired architecture;
- replaces the categorical bottleneck with a continuous Gaussian inner latent;
- uses WavLM semantic distillation;
- uses the WavLM output layer as the distillation target;
- is trained independently from the language model.

The paper states that its TTS training mixture contains 88,000 hours from public datasets: AMI,
Earnings22, GigaSpeech, SPGISpeech, TED-LIUM, VoxPopuli, LibriHeavy, and Emilia. The exact curated
training manifest and preprocessing pipeline are not released.

Inspection of released multilingual weights suggests that some encoder components are shared while
language releases change at least some latent projection, latent statistics, decoder-side, text, and
FlowLM weights. Therefore, treat VAE language independence as a hypothesis to test, not an
assumption.

### 3.5 Repository limitation

The public repository is currently an inference repository. It does not contain the full-sequence
trainer, LSD training loss, data loader, optimizer setup, alignment pipeline, CFG training pipeline,
or latent-distillation pipeline. The inference `FlowLMModel.forward` path asserts that decode steps
are greater than zero.

## 4. Independent Reconstruction Scope

There is no public Pocket TTS trainer to modify. The project must implement the missing pieces and
validate them through observable behavior rather than comparison against a private reference.

### 4.1 Public assets available

- Public 6-layer and 24-layer multilingual inference checkpoints
- Public per-language 4,000-token SentencePiece models
- Public inference architecture and weight-loading code
- Public Mimi-derived encoder and decoder inference code
- Public CALM paper equations and hyperparameters
- Public Lagrangian Self-Distillation paper
- Public maintainer comments about prompt construction, independent VAE training, input
  projection, and WavLM distillation

### 4.2 Components that must be independently implemented

- Full-sequence, batched, non-streaming training forward pass
- Data loader, bucketing, padding, masks, and distributed sampling
- Online or cached VAE-latent extraction
- Latent normalization-statistics estimation and synchronization
- Word/audio alignment and random prompt/target cuts
- Flow Matching objective
- LSD objective, stop-gradient behavior, derivatives, and adaptive weighting
- EOS targets, EOS loss, and loss weighting
- Conditional/unconditional text paths for latent CFG
- Head batch multiplier
- Teacher-side latent CFG
- 24-layer-to-6-layer latent distillation
- Checkpointing, resume, and public `safetensors` export
- Indonesian evaluation and failure-analysis pipeline

### 4.3 Unknowns to treat as experiment variables

The following are not reliably specified by public artifacts. Do not silently choose values and
later treat them as facts.

1. Best public 24-layer initialization for Indonesian
2. Exact parameters adapted when Kyutai added European languages
3. Prompt-duration and target-duration distributions
4. Alignment model and DTW feature representation
5. Poor-alignment filtering policy
6. Transcript normalization before alignment and tokenization
7. Exact EOS label construction and loss weight
8. Exact estimation and update rules for `emb_mean` and `emb_std`
9. Exact adaptive-weight network and gradient handling
10. Text-condition dropout probability for CFG training
11. Teacher CFG coefficient best suited to Indonesian
12. Mixed-precision and distributed-training settings
13. Whether copied LSD-head weights should remain frozen during distillation

Every unknown must have:

- a default hypothesis;
- a cheap falsification experiment;
- a logged configuration;
- a decision before full-scale training.

### 4.4 Default clean-room hypotheses

Use these as initial implementations, not as confirmed facts.

| Area | Initial hypothesis | Falsification test |
| --- | --- | --- |
| Sequence layout | Audio-prompt prefix, then target-text prefix, then latent BOS, then shifted target latents | Compare offline teacher-forced next-frame outputs with deterministic streaming execution |
| Next-frame shift | Backbone position `s` predicts target latent `s`, conditioned only on target latents before `s` | Synthetic causal-leakage and off-by-one overfit tests |
| Target latent normalization | Train on `(raw_latent - emb_mean) / emb_std`; reverse before decoding | Normalize/de-normalize reconstruction and public-checkpoint parity |
| Prompt representation | Encode raw prompt audio and project it to the Transformer dimension using `speaker_proj_weight` | Compare prompt prefix produced by training code with public runtime state |
| EOS target | Positive at the final valid target frame, negative before it, masked after it | Fixed-length and variable-length overfit tests |
| VAE policy | Freeze the selected public VAE bundle during initial FlowLM experiments | Compare frozen baseline with narrowly adapted components only after codec evaluation |
| CFG training | Randomly drop text condition while retaining audio prompt condition | Verify conditional/unconditional states and run coefficient sweep |
| Head multiplier | Reuse each backbone state for independent `(noise, s, t)` samples and average head losses | Compare against explicit repeated samples |
| Teacher initialization | Start from the best passing public 24-layer bundle and replace/remap only text embeddings required by the new tokenizer | Equal-exposure comparison against scratch and other public bundles |
| Text embedding replacement | Copy embeddings for identical SentencePiece strings where safe; initialize unmatched Indonesian pieces | Compare mapping coverage and short-run convergence against full random initialization |

### 4.5 Clean-room reconstruction gate

This stage passes only when:

- the public inference architecture and the training architecture share a verified state-dict
  contract;
- a public checkpoint produces matching offline full-sequence and streaming inference outputs
  within numerical tolerance;
- the independently implemented FM and LSD objectives pass analytical and numerical tests;
- a single example and a fixed batch can be overfit;
- a 10-100 hour run produces intelligible, text-following speech on held-out text;
- checkpoint resume and public `safetensors` export are reproducible;
- two independent runs show the same broad learning behavior.

Do not start a 1,000-hour or full-data run until this gate passes.

### 4.6 Strategic fallback

Exact reproduction is not required if a compatible alternative is demonstrably better. If the
independent LSD trainer repeatedly fails the clean-room gate after the implementation has passed
unit and gradient checks:

1. isolate Flow Matching-only training as a diagnostic baseline;
2. test a consistency-model objective with the same public inference contract;
3. test direct fine-tuning of a public 24-layer model with the simplest stable objective;
4. consider a CALM-compatible trainer whose final checkpoint can still use Pocket's VAE and
   streaming runtime;
5. compare against training a mature open TTS architecture on the same Indonesian data.

Continue with Pocket TTS only if its expected deployment advantage justifies the additional
research risk.

### 4.7 Proposed implementation boundaries

Keep independent training code separate from the stable inference package until the public-runtime
contract is proven.

| Proposed area | Responsibility |
| --- | --- |
| `training/config/` | Strict training, data, optimizer, loss, and experiment configurations |
| `training/data/` | Manifest schema, filtering, sampling, alignment, prompt cuts, latent cache |
| `training/models/` | Batched teacher-forced wrappers around public model components |
| `training/losses/` | FM, LSD, adaptive weighting, EOS, and distillation objectives |
| `training/eval/` | CER/WER, codec, speaker, failure, long-form, and benchmark evaluation |
| `training/export/` | Strict conversion to the public inference state-dict/config contract |
| `training/scripts/` | Preprocessing, train, evaluate, distill, and export entry points |
| `training/tests/` | Mathematical, causal, padding, gradient, resume, parity, and overfit tests |

The public `pocket_tts/` modules should remain the source of truth for deployable architecture where
possible. Training wrappers may add batching and full-sequence behavior, but export tests must prove
that they have not silently changed the runtime model.

## 5. Experiment Principles

### 5.1 Change one major variable at a time

For each experiment, record:

- immutable experiment ID;
- parent checkpoint;
- data-manifest version;
- tokenizer and normalization version;
- code commit and configuration;
- trainable/frozen parameter groups;
- optimizer state and random seed;
- number of audio hours sampled;
- automated and human evaluation results;
- decision and reason.

### 5.2 Compare at equal audio exposure

Compare training runs after the same number of sampled audio hours, not only the same number of
steps. At the paper's batch size and sample duration:

- each step samples approximately 2.13 audio hours;
- one raw 11,246.27-hour LEMAS-ID epoch is approximately 5,272 steps;
- 20,000 steps is approximately 3.8 raw-data epochs;
- 60,000 steps is approximately 11.4 raw-data epochs.

These raw-data epoch estimates are planning references only. Report exposure separately for every
quality tier because intentional oversampling means one effective epoch is not a meaningful quality
comparison.

### 5.3 Use confidence intervals

Report uncertainty for all primary metrics:

- bootstrap confidence intervals for CER/WER;
- speaker-stratified confidence intervals for speaker similarity;
- confidence intervals for MOS or pairwise preference;
- repeated benchmark runs for latency and real-time speed.

### 5.4 Prevent test-driven overfitting

Maintain:

- a frequently used development set;
- a restricted release-candidate test set;
- a final holdout set evaluated only at major milestones.

### 5.5 Compute escalation policy

Do not use dataset scale to hide implementation uncertainty.

| Compute tier | Allowed work | Gate required to advance |
| --- | --- | --- |
| Local or single GPU | Unit tests, public-checkpoint parity, codec evaluation, one-example and one-batch overfit | Mathematical, causal, padding, and export tests pass |
| 10-100 hour runs | Clean-room trainer qualification and objective controls | Intelligible held-out speech and repeatable learning trajectory |
| 100-500 hour runs | Initialization, tokenizer, learning-rate, and freeze-policy selection | Stable winner across equal-exposure comparisons |
| 1,000 hour run | Teacher qualification across speakers/domains | Stage 8 quality and scaling gates pass |
| Full retained-data run | Final teacher training | No unresolved trainer-contract, LEMAS-data, governance, or evaluation blocker |
| Student distillation | CPU deployment model | Teacher checkpoint passes teacher gate |

## 6. Stage 0: Dataset Governance and Inventory

### Goal

Determine how much of the 11,246.27-hour LEMAS Indonesian pool is legally usable, measurable,
leakage-safe, and structurally suitable for Pocket TTS.

### Confirmed starting inventory

- 11,659,550 Indonesian utterances totaling 11,246.27 hours
- mean utterance duration 3.472 seconds
- 85,967,394 normalized words, or 7.373 words per utterance on average
- MP3 audio at preserved original sampling rates
- normalized transcript plus per-word start, end, and confidence
- source mixture including GigaSpeech2 and YODAS
- no public manifest field explicitly declaring speaker, recording/session, or upstream source

### Required quality tiers

Create immutable manifests for at least these tiers. The final hours in each tier must be measured,
not assumed in advance.

| Tier | Purpose | Initial admission rule |
| --- | --- | --- |
| Gold | Evaluation, codec tests, first trainer qualification, and human listening |  human-audited transcript/alignment; clean single-speaker speech; no overlap/music; leakage-safe identity |
| Silver | Main adaptation and teacher training | strong ASR/transcript agreement; high alignment confidence; acceptable acoustic and speaker-purity scores |
| Bronze | Later robustness exposure or controlled ablations | Remaining legally usable LEMAS after basic validity checks; sampled at low weight and never allowed to dominate |
| Quarantine | Excluded pending remediation | likely speaker leakage, weak transcript/alignment, overlap/music, corrupt audio, or unsafe content |

Do not define Gold merely as the top percentile of an automatic score. Manually audit it. Initial
Silver thresholds should be stricter than the LEMAS release filter and calibrated using human
review; for example, begin experiments around mean alignment confidence `>=0.9` plus limits on the
fraction of low-confidence words.

### Required manifest fields

Each utterance should include:

- unique utterance ID;
- source dataset and source recording ID;
- original LEMAS key and shard;
- audio path and checksum;
- transcript and normalized transcript;
- duration and sample rate;
- speaker ID when known;
- recording/session ID;
- language and code-switch labels;
- region/accent label when known;
- gender/age metadata only when lawfully available and useful for balancing;
- channel, noise, overlap, and quality labels;
- alignment summary statistics, ASR agreement, and quality tier;
- split assignment;
- exclusion reason when filtered.

### Experiments

- Compute duration, speaker, source, domain, and quality distributions.
- Determine whether LEMAS keys can be mapped back to upstream source videos/recordings and adjacent
  segments.
- Determine whether reliable speaker IDs can be recovered or inferred through diarization and
  speaker embeddings.
- Run near-duplicate audio detection.
- Run transcript duplicate and template detection.
- Use speaker embeddings to detect speaker leakage across splits.
- Manually audit random and low-confidence samples from every source.
- Estimate clean, noisy, conversational, code-switched, and regional-accent hours.
- Decode MP3 once, inspect original sample-rate distribution, resample to 24 kHz mono, and avoid
  lossy re-encoding in the training cache.
- Measure transcript agreement using an independent Indonesian ASR model and manually review its
  disagreements.
- Produce retained-hour and speaker-count estimates for Gold, Silver, Bronze, and Quarantine.

### Success gate

- 100% of retained samples have valid audio checksums and parsable transcripts.
- No known source-recording or speaker overlap exists between training, development, and test.
- Duplicate and near-duplicate rates are measured and controlled.
- The quantity and characteristics of every quality tier are reported.
- A prompt-pairing and sequence-construction strategy passes its own audit before training.
- A manually verified gold evaluation set exists before model training begins.

### Failure signals

- Public LEMAS keys cannot be mapped to source/session identity and inferred identity is too
  unreliable for leakage-safe splits.
- Speaker identity cannot be separated between train and test.
- Most transcripts are weak ASR outputs without a reliable quality estimate.
- The dataset is dominated by a small number of speakers or a single acoustic domain.

## 7. Stage 1: Indonesian Evaluation Suite

### Goal

Create the stable measurement system used to make every later decision.

### Test partitions

Build speaker-disjoint partitions for:

- clean read speech;
- conversational speech;
- broadcast or formal speech;
- noisy or far-field speech;
- regional Indonesian accents;
- Indonesian-English code-switching;
- names, places, and loanwords;
- numbers, money, dates, times, units, and abbreviations;
- short utterances;
- paragraph and long-form generation;
- voice cloning with same-domain and cross-domain prompts.

The gold evaluation audio and transcripts must be manually verified.

Use the 500-utterance LEMAS Indonesian evaluation subset as a comparability partition, not as the
only test set. It contains only 47.20 minutes and was selected using automatic alignment criteria.
Build an independent Indonesian release test outside the LEMAS/GigaSpeech2/YODAS source pool when
possible.

### Baselines

Evaluate:

- natural reference audio;
- the best currently available Indonesian TTS systems;
- the unadapted released Pocket TTS models;
- codec reconstructions of reference audio;
- a simple single-speaker or non-voice-cloning baseline if available.

### Metrics

Primary:

- normalized character error rate;
- word error rate after Indonesian-aware normalization;
- human naturalness preference;
- human speaker-similarity preference;
- severe-failure rate;
- real-time speed and first-audio latency.

Diagnostic:

- raw CER before normalization;
- phoneme or minimal-pair error rate;
- speaker-embedding cosine similarity;
- duration error;
- truncation and repetition rate;
- PESQ, STOI, and ViSQOL for codec reconstruction;
- quality metrics broken down by domain and text category.

### ASR evaluator calibration

Before using ASR metrics to judge TTS:

1. Run the evaluator on natural reference audio.
2. Run it on codec-reconstructed reference audio.
3. Manually inspect at least 200 evaluator errors.
4. Verify that the normalizer does not hide semantic errors.
5. Report the evaluator's error floor for every test partition.

### Success gate

- Metrics can distinguish natural audio, codec reconstruction, and weak TTS baselines.
- Human review agrees directionally with automated metrics.
- Test partitions expose known Indonesian text-normalization and pronunciation failures.
- Re-running evaluation produces stable results within the predefined tolerance.

## 8. Stage 2: Text Normalization and Tokenizer

### Goal

Create a text representation that covers production Indonesian and yields manageable sequence
lengths.

### Normalization categories

The normalizer must define behavior for:

- cardinal and ordinal numbers;
- decimals, percentages, ranges, and fractions;
- `Rp` and other currency formats;
- dates, years, and times;
- phone numbers;
- measurements and units;
- common abbreviations and titles;
- initials and acronyms;
- URLs, email addresses, and social handles;
- punctuation and quotation marks;
- Indonesian-English code-switching;
- informal spellings when included in the target product;
- Arabic-derived religious terms and common foreign loanwords.

Preserve both original and normalized text. Never irreversibly overwrite source transcripts.

### Tokenizer candidates

Start with:

- Indonesian-focused SentencePiece, vocabulary 4,000;
- Indonesian plus deliberately sampled English/code-switch text, vocabulary 4,000;
- optionally Indonesian plus English, vocabulary 8,000 if 4,000 causes unacceptable fragmentation.

Use the same tokenizer for the teacher and distilled student.

### Measurements

- tokens per word and tokens per second;
- unknown/byte-fallback use;
- sequence-length percentiles;
- fragmentation by domain and code-switch category;
- coverage of names, abbreviations, and normalized forms;
- maximum-chunk exceedance rate in the inference text splitter.

### Initial success gate

- No critical normalized symbol is unrepresentable.
- Byte fallback is rare and manually explained.
- The chosen tokenizer reduces Indonesian token count materially versus released foreign-language
  tokenizers.
- No evaluation category has pathological fragmentation.
- At least 99.9% of production-style test prompts fit the agreed chunking limit after normal
  sentence splitting.
- Human reviewers approve normalization for every critical category.

### Failure signals

- Normalization creates ambiguous or semantically incorrect spoken forms.
- Code-switched English becomes severely fragmented.
- The tokenizer performs well on clean transcripts but poorly on product-style text.

## 9. Stage 3: VAE and Codec Suitability

### Goal

Determine whether an existing VAE checkpoint can faithfully represent Indonesian speech.

### Candidate checkpoints

Evaluate the VAE components from every relevant released language checkpoint, including at least
the available 24-layer language releases. Do not choose the source model only by linguistic
similarity.

Treat each public language checkpoint as a coupled bundle containing VAE-side weights, latent
statistics, speaker projection, FlowLM, and text embedding. Evaluate complete bundles first. Do not
mix an encoder, decoder, latent statistics, or FlowLM from different bundles until a compatibility
experiment proves the mixed path reconstructs and generates correctly.

### Evaluation protocol

For each candidate:

1. Encode and reconstruct the Indonesian gold audio.
2. Measure reconstruction metrics.
3. Run the calibrated Indonesian ASR evaluator.
4. Run speaker-similarity evaluation.
5. Conduct blinded human listening on minimal pairs and diverse speakers.
6. Break down results by accent, gender, pitch range, and domain.

Pay special attention to:

- `/ng/` and `/ny/` contrasts;
- `/sy/`, `/kh/`, and glottal behavior;
- schwa versus `/e/`;
- reduplication;
- Indonesian stress and rhythm;
- loanwords and regional accents.

### Initial success gate

- Codec reconstruction adds no more than 0.5 absolute CER points or 10% relative CER, whichever is
  stricter after evaluator calibration.
- Mean speaker-embedding similarity drops by no more than 0.03 from original-to-original
  comparisons.
- No critical phoneme category has a systematic human-detectable failure.
- At least 90% of human ratings classify reconstruction as good or better, or reconstruction is not
  significantly worse than the best released candidate.

### Decision

- If a candidate passes, freeze the VAE for initial teacher experiments.
- If all candidates fail only in the 32-dimensional projection or decoder path, adapt those
  components independently.
- If the shared encoder also fails, plan independent VAE training or adaptation before full teacher
  training.

Do not jointly train the VAE and FlowLM in initial experiments.

## 10. Stage 4: Alignment and Voice-Prompt Pipeline

### Goal

Produce correct prompt/target examples matching the publicly described prompt construction method.

### Pipeline

1. Preserve the original LEMAS transcript, normalized alignment transcript, and provided word
   timestamps/confidence.
2. Re-score transcript/audio agreement and re-align after any clip merging or material audio
   transformation.
3. Select only prompt/target pairs whose speaker identity, source boundaries, and alignments pass
   validation.
4. Construct a prompt and target using one of the explicitly tested strategies below.
5. Mask prompt frames from target losses.
6. Record source segments, speaker confidence, alignment confidence, prompt duration, target
   duration, cut boundary, and construction strategy.

### Prompt and sequence strategies to compare

| Strategy | Construction | Main risk |
| --- | --- | --- |
| Same-utterance cut | Use the public Pocket method: random valid word cut; prefix audio is prompt and suffix is target | Most LEMAS clips are too short to provide both a useful prompt and target |
| Contiguous merge | Merge adjacent segments from the same recovered recording and same verified speaker, then cut between words | Requires reliable source order, diarization, and clean boundaries |
| Same-speaker separate prompt | Pair target clip with a different verified clip from the same speaker | Requires highly reliable speaker identity and differs from the described Pocket recipe |

Never merge or pair clips using only shard proximity or an unverified filename pattern. Never use a
cross-speaker prompt as a positive voice-conditioning example.

### Experiments

- Compare alignments against a manually aligned sample.
- Inspect cuts around silence, punctuation, hesitations, and code-switch boundaries.
- Test prompt-duration distributions.
- Test behavior for short utterances and poor alignments.
- Confirm that prompt audio and target text/audio correspond exactly.
- Compare same-utterance, contiguous-merge, and same-speaker separate-prompt strategies on held-out
  speaker similarity and intelligibility.
- Manually inspect merged boundaries for duplicated words, missing words, music, overlap, and
  speaker changes.

### Initial success gate

- At least 98% of sampled examples pass automated alignment and boundary validation.
- Median word-boundary error is at most 40 ms and the 95th percentile is at most 120 ms on the
  manually aligned audit set.
- No prompt frame contributes to the target LSD/FM/EOS losses.
- Fewer than 0.5% of manually audited examples contain prompt/target transcript leakage or
  mismatch.
- Prompt duration and target duration match the agreed training distributions.
- Fewer than 0.5% of manually audited positive prompt/target pairs contain a speaker mismatch.
- The selected strategy materially improves unseen-speaker conditioning over an unconditioned
  control and does not regress intelligibility.

## 11. Stage 5: Latent Dataset and Statistics

### Goal

Create reproducible training targets and validate latent normalization.

### Approach

Precompute latents when practical. For all 11,246.27 raw hours, storing 32-dimensional float16
latents at 12.5 Hz requires approximately 32.4 GB before metadata and storage overhead. This is
small enough to make latent caching attractive. Cache each quality tier independently so data can
be promoted, quarantined, or reweighted without rebuilding unrelated tiers.

Store:

- VAE checkpoint hash;
- input audio checksum;
- latent tensor checksum;
- latent length;
- valid-frame mask;
- prompt/target boundary;
- text tokens;
- normalization and tokenizer versions.

### Experiments

- Compare cached and online latents.
- Decode random cached latents and compare with online reconstruction.
- Estimate `emb_mean` and `emb_std` by source, domain, and full dataset.
- Confirm distributed workers produce identical statistics.
- Test float16 versus float32 latent storage.

### Initial success gate

- Cached and online latent differences are within numerical tolerance.
- Random cached latents reconstruct correctly.
- No NaN, infinity, shape, or mask errors exist in a large random audit.
- Latent statistics are stable across repeated estimates.
- The final normalization behavior is explicit, versioned, and stable across distributed workers.

## 12. Stage 6: Trainer Reproduction and Unit Validation

### Goal

Prove the trainer is correct before evaluating model quality.

### Component contracts and success definitions

| Component | Required behavior | Component success |
| --- | --- | --- |
| Dataset sampler | Produces source-balanced, speaker-aware, duration-bucketed examples | Repeated seeded runs select identical example IDs; observed source weights remain within 1% of configured weights over a large audit |
| Batch collator | Pads text, prompt, and target latents without leaking padding into losses | Changing padded values does not change any valid-frame loss or gradient |
| Prompt/target builder | Uses prompt audio only as prefix and target text/audio only as prediction target | Synthetic boundary tests prove no prompt frame or future target frame enters the wrong loss/input |
| Latent extractor | Produces the exact 32-dimensional, 12.5 Hz representation expected by the selected checkpoint | Encoded shapes and frame counts match the public runtime; cached and online latents agree within tolerance |
| Latent normalization | Centers/scales training targets and reverses the transform for decoding | Normalize/de-normalize round trip is numerically stable; decoded normalized targets match direct reconstruction |
| Teacher-forced backbone | Predicts position `s` from permitted prefix and positions before `s` | Causal leakage tests show that modifying future target frames cannot alter earlier backbone outputs |
| Flow Matching loss | Learns the public flow target for synthetic distributions | Loss and gradients match a hand-computed synthetic case and converge on a toy Gaussian task |
| LSD loss | Implements the public two-time self-distillation equations and stop-gradient behavior | JVP/finite-difference checks pass; toy trajectory error decreases; no unintended teacher-branch gradients |
| Adaptive weighting | Balances objectives without collapsing useful gradients | Weight values remain finite; disabling it produces the expected controlled difference; it does not dominate total gradient norm |
| Head batch multiplier | Reuses backbone states across independent noise/time samples | Multiplier `1` matches the unexpanded loss; multiplier `N` matches an explicit repeated reference within tolerance |
| EOS head | Learns correct stopping behavior | Fixed-batch overfit predicts EOS at the target frame; early/late EOS diagnostics improve together |
| CFG training path | Produces conditional and unconditional backbone representations | Condition dropout is measurable; latent CFG changes outputs in the expected direction without shape/state errors |
| Checkpoint/resume | Restores the entire training state | Interrupted and uninterrupted runs match within the agreed tolerance after the resume point |
| Export adapter | Converts training weights into the public inference state-dict contract | Strict public loader succeeds; deterministic trainer-side and public-runtime generation agree |
| Latent distillation | Teaches a smaller backbone to match CFG-guided teacher states | Distillation L2 falls on train and held-out data; student generation approaches teacher behavior |

### Required trainer checks

- Flow Matching loss matches its analytical target on synthetic data.
- LSD loss matches the public equations and passes finite-difference/JVP tests.
- Batch split is 75% FM and 25% LSD.
- Adaptive weighting has expected gradients and does not absorb all useful gradient.
- Head batch multiplier has correct loss scaling.
- Text CFG dropout and unconditional path are correct.
- EOS labels and masks are correct.
- Padding does not affect latent or EOS losses.
- Teacher forcing and causal masks are correct.
- Gradient accumulation and distributed reduction are correct.
- Checkpoint resume restores optimizer, scheduler, scaler, RNG, and data position.

### Experiments

1. **Single-example overfit:** repeatedly train one example.
2. **Single-batch overfit:** repeatedly train one fixed batch.
3. **Tiny dataset:** train on 10-100 hours.
4. **Checkpoint resume:** compare continuous and interrupted runs.
5. **Public export:** export a checkpoint and run it through the inference repository.
6. **Offline/streaming parity:** compare full-sequence and frame-by-frame inference.
7. **Gradient audit:** log per-module gradient norms and contribution from every loss.
8. **FM-only control:** train a tiny control model without LSD to isolate objective failures.

### Initial success gate

- All loss components remain finite.
- Single-example and single-batch losses fall by at least 90% from their initial values.
- Overfit generation is intelligible and follows target text.
- Continuous and resumed runs remain within the agreed numerical tolerance.
- Exported inference output matches trainer-side inference.
- Offline and streaming outputs match within numerical tolerance under deterministic sampling.
- Each intended trainable module receives finite, non-zero gradients.
- FM-only and combined FM/LSD controls behave as predicted by their objectives.
- No unexplained train/eval mismatch remains.

### Clean-room trainer qualification gate

Unit tests and a falling loss are necessary but not sufficient. The independent trainer is qualified
for larger experiments only when a 10-100 hour multi-speaker run:

- produces intelligible speech for held-out Indonesian text;
- preserves the requested unseen prompt voice better than an unconditioned control;
- improves held-out CER across at least three consecutive evaluations;
- has a severe-failure rate below 20% and trending downward;
- survives checkpoint resume and export without changing generation behavior;
- reproduces its broad learning trajectory with a second seed.

If this gate fails, return to component isolation. Do not compensate by adding more data or GPUs.

## 13. Stage 7: Initialization and Pilot Experiments

### Goal

Select the starting checkpoint, tokenizer, frozen parameter groups, and initial learning rate before
full-scale training.

### Experiment matrix

Run equal-exposure pilots using a high-quality 100-500 hour subset.

| Variable | Candidates |
| --- | --- |
| Teacher initialization | Best released 24-layer candidates, plus scratch if budget allows |
| Tokenizer | Indonesian 4k, Indonesian+English 4k, optional Indonesian+English 8k |
| Text embedding initialization | Random; identical-piece remap plus random unmatched pieces |
| VAE | Best passing frozen candidate; optionally adapted VAE candidate |
| Trainable parameters | Text embedding only; embedding+FlowLM; full teacher excluding VAE |
| Learning rate | Conservative adaptation rates around the published `1e-4` recipe |
| Prompt schedule | Publicly described random word-boundary cuts; controlled duration alternatives |

Do not run the entire Cartesian product. Use sequential decisions:

1. Select tokenizer using text metrics.
2. Select VAE using reconstruction metrics.
3. Select teacher initialization using short equal-exposure runs.
4. Select trainable parameter groups and learning rate.

### Pilot success gate

- Generation is recognizably Indonesian and follows text.
- CER improves consistently with additional audio exposure.
- No catastrophic collapse, runaway EOS behavior, or major voice-conditioning failure occurs.
- The selected initialization beats scratch or reaches the same quality with materially less compute.
- At least two seeds show the same ranking for the selected configuration.

### Stop conditions

Stop a pilot early when:

- loss becomes non-finite;
- generated audio collapses for two consecutive evaluations;
- EOS failure rate exceeds 20% and continues worsening;
- the run is clearly dominated by a cheaper candidate at equal exposure.

## 14. Stage 8: 1,000-Hour Teacher Qualification

### Goal

Prove that the selected recipe scales beyond a small clean subset and generalizes across speakers and
domains.

### Training data

Use the best approximately 1,000 hours from Gold and Silver, balanced across speakers and the
intended product domains. Do not simply select the easiest read-speech data, and do not include
Bronze merely to reach the nominal hour target.

### Measurements

- full evaluation-suite CER/WER;
- human naturalness and speaker similarity;
- prompt robustness;
- domain and accent breakdowns;
- long-form failures;
- EOS and duration errors;
- train/eval loss behavior;
- performance against the 100-500 hour pilot.

### Success gate

- The model improves over the pilot on held-out data.
- No major domain or accent partition regresses without an understood cause.
- Voice cloning works for unseen speakers.
- Severe-failure rate is below 5%.
- Human raters prefer it to the unadapted Pocket baseline by a clear margin.
- Scaling curves support proceeding to the full dataset.

## 15. Stage 9: Full Retained-Data Teacher Training

### Goal

Train the strongest practical Indonesian 24-layer teacher using the retained and explicitly
weighted LEMAS tiers. "Full" does not mean every released LEMAS clip.

### Initial schedule

Use the published recipe as the starting hypothesis, then adapt based on pilot scaling:

- batch size 128 as a global-batch starting hypothesis;
- 60-second samples only if validated same-speaker sequence construction can support them;
- otherwise use duration-bucketed variable-length training and compare it against constructed
  longer sequences;
- head batch multiplier 8;
- AdamW with `beta1=0.9`, `beta2=0.95`;
- cosine schedule;
- initial learning-rate search around `1e-4`;
- 20,000-60,000 steps as the first planning range for adaptation;
- evaluate frequently during the first 5,000 steps and at fixed audio-exposure intervals.

This range is a planning estimate, not a promise. Continue or stop based on held-out scaling curves,
not epoch count alone.

### Data sampling

Use explicit sampling weights so that large noisy sources do not overwhelm smaller high-quality or
accent-diverse sources. Begin with Gold/Silver-focused adaptation, then introduce Bronze only
through a controlled ablation if it improves held-out robustness. Track effective sampled hours by
source, speaker, domain, and quality tier.

### Teacher success gate

- Meets the final model-quality gates or establishes a strong upper bound that the student can
  reasonably retain.
- Validation metrics are stable or improving at the selected checkpoint.
- No critical evaluation partition is silently failing.
- Voice cloning works across unseen speakers and domains.
- Human evaluation confirms naturalness and speaker similarity.
- The checkpoint, data, and evaluation are reproducible.

### Checkpoint selection

Do not select only by lowest validation loss. Select using a documented weighted score containing:

- normalized CER;
- human naturalness;
- speaker similarity;
- severe-failure rate;
- long-form stability;
- domain fairness;
- generation behavior at the intended sampling parameters.

## 16. Stage 10: Latent Distillation to the 6-Layer Student

### Goal

Produce the small CPU deployment model while retaining teacher quality.

### Reference method

- Apply latent CFG to the 24-layer teacher with the selected coefficient, initially 1.5.
- Train a 6-layer student backbone to match the CFG-guided teacher representation using L2 loss.
- Copy the teacher's LSD sampling MLP to the student.
- Preserve tokenizer, VAE, voice-prompt interface, and public inference contract.

### Experiments

- CFG coefficient sweep around the teacher optimum.
- Student depth comparison only if the 6-layer target fails.
- Distillation data sampling and duration comparison.
- Frozen versus lightly adapted copied MLP, only after the reference method is reproduced.
- Student evaluation at identical generation settings to teacher.

### Initial success gate

- Student normalized CER is within 10% relative of the teacher.
- Human naturalness and speaker-similarity preference do not show a statistically significant
  student regression.
- Severe-failure rate increases by no more than 0.5 absolute percentage points.
- Student meets CPU real-time and first-audio latency release gates.
- The copied MLP and exported weights load through the existing inference implementation.

### Failure response

If quality drops too far:

1. verify representation targets and masking;
2. increase distillation data exposure;
3. tune the teacher CFG coefficient;
4. inspect failures by text/domain category;
5. consider an intermediate-depth student before changing the LSD head.

## 17. Stage 11: Packaging and Release Qualification

### Goal

Integrate the Indonesian model without breaking Pocket TTS behavior.

### Required artifacts

- Indonesian YAML config;
- tokenizer model;
- voice-cloning and non-voice-cloning checkpoints as applicable;
- predefined Indonesian voice states with documented consent;
- default Indonesian text and voice;
- model card and dataset summary;
- automated evaluation report;
- benchmark report;
- release notes and known limitations.

### Integration checks

- `TTSModel.load_model(language="indonesian")`
- CLI `generate`, `serve`, and `export-voice`
- local config loading
- streaming generation
- long-text splitting
- short-text handling
- punctuation and semicolon behavior
- voice-state import/export
- quantization compatibility
- all existing repository tests

### Release gate

- All final success requirements pass.
- No critical or high-severity integration bugs remain.
- The exact release artifact passes a final restricted holdout evaluation.

## 18. Recommended First Experiments

Run these in order.

| ID | Experiment | Purpose | Pass condition |
| --- | --- | --- | --- |
| D01 | LEMAS quality-tier audit | Measure usable hours instead of assuming 11,246 hours | Gold/Silver/Bronze manifests pass manual calibration |
| D02 | Source/session/speaker recovery | Enable leakage-safe splitting and prompt pairing | Identity strategy passes manual and embedding audits |
| D03 | Prompt/sequence strategy comparison | Solve the short-clip mismatch | Selected strategy passes alignment, speaker, and conditioning gates |
| D04 | Independent Indonesian holdout construction | Prevent LEMAS-only evaluation bias | Manually verified, leakage-safe holdout is frozen |
| E00 | Public checkpoint offline/streaming parity | Validate reconstructed model contract | Deterministic outputs match within tolerance |
| E01 | Indonesian evaluation-suite calibration | Establish trustworthy metrics | Natural, codec, and weak TTS systems are correctly ranked |
| E02 | Indonesian text normalization audit | Prevent text-side ceiling | Critical categories pass human review |
| E03 | Tokenizer comparison | Select vocabulary | Best candidate has low fragmentation and production coverage |
| E04 | Released VAE reconstruction comparison | Select or reject frozen VAE | At least one candidate passes codec gate |
| E05 | Alignment and prompt-cut audit | Validate voice-cloning examples | Alignment/prompt gate passes |
| E06 | Sequence-layout and causal-shift tests | Validate trainer input/target contract | Offline/streaming, leakage, and off-by-one tests pass |
| E07 | FM/LSD mathematical and gradient tests | Validate independent loss implementation | Analytical, numerical, and gradient tests pass |
| E08 | Trainer single-batch overfit | Validate masks and optimization | Overfit and export gates pass |
| E09 | 10-100 hour clean-room trainer qualification | Prove intelligible learning | Held-out speech is intelligible and follows text |
| E10 | 100-500 hour 24-layer initialization comparison | Select source checkpoint | Winner stable across equal-exposure runs |
| E11 | 1,000-hour teacher qualification | Confirm scaling | Stage 8 gate passes |
| E12 | Full teacher run | Produce quality ceiling | Teacher gate passes |
| E13 | Student distillation | Produce deployable Pocket model | Student and CPU gates pass |
| E14 | Release qualification | Validate exact artifact | Final release gate passes |

## 19. Experiment Report Template

Use this template for every consequential experiment.

```markdown
# Experiment <ID>: <name>

## Decision
What decision will this experiment enable?

## Hypothesis
What do we expect and why?

## Configuration
- Parent checkpoint:
- Code commit:
- Data manifest:
- Normalizer:
- Tokenizer:
- VAE:
- Trainable parameters:
- Optimizer/schedule:
- Batch/sample duration:
- Steps and sampled audio hours:
- Seeds:

## Results
- Primary metrics with confidence intervals:
- Diagnostic metrics:
- Human evaluation:
- Failure examples:
- Compute and runtime:

## Interpretation
What did the experiment teach us?

## Decision
Adopt, reject, repeat, or escalate.

## Artifacts
Links to configuration, logs, checkpoint, samples, and evaluation report.
```

## 20. Risk Register

| Risk | Early signal | Mitigation |
| --- | --- | --- |
| Training implementation mismatch | Loss decreases but speech is unintelligible | Enforce mathematical, parity, gradient, and overfit gates first |
| Public recipe is underspecified | Multiple plausible implementations behave differently | Treat unknowns as controlled experiments and preserve strong baselines |
| Codec loses Indonesian phonetic detail | Reconstruction CER/minimal-pair failures | Independently adapt VAE components before FlowLM |
| Weak transcripts cap quality | High disagreement in manual audits | Quality tiers, filtering, transcript correction |
| Short clips cannot support useful prompt/target examples | Prompt or target duration collapses after word cuts | Recover contiguous sessions, verify same-speaker pairing, or use a validated separate-prompt strategy |
| Source/session metadata is unavailable | Cannot create leakage-safe splits or contiguous sequences | Recover upstream mapping; otherwise restrict use or replace affected data |
| MP3 and mixed sample rates hurt codec targets | Codec metrics regress by source/sample rate | Decode once, resample consistently, filter poor sources, avoid lossy re-encoding |
| Speaker leakage inflates voice metrics | Unexpectedly high similarity on test | Speaker-embedding leakage scan and strict split policy |
| Text normalization hides semantic errors | Low normalized CER but wrong spoken content | Report raw CER and human category tests |
| 6-layer student loses too much quality | Teacher good, student regresses | Fix distillation targets, exposure, and CFG before changing head |
| Data imbalance harms accents/domains | Aggregate improves while partitions regress | Weighted sampling and partition release gates |
| EOS behavior fails | Truncation or runaway generation | Dedicated EOS diagnostics and balanced targets |
| Joint VAE/FlowLM instability | Reconstruction or generation suddenly collapses | Train/adapt VAE independently |
| Compute is spent before pipeline validation | Large run fails basic checks | Enforce stage gates and equal-exposure pilots |

## 21. Sources and Evidence

- [Continuous Audio Language Models](https://arxiv.org/abs/2509.06926)
- [Lagrangian Self-Distillation](https://arxiv.org/abs/2505.18825)
- [Pocket TTS repository](https://github.com/kyutai-labs/pocket-tts)
- [Public Pocket TTS model files](https://huggingface.co/kyutai/pocket-tts)
- [Training/fine-tuning code discussion](https://github.com/kyutai-labs/pocket-tts/issues/30)
- [Kyutai voice-prompt training clarification](https://github.com/kyutai-labs/pocket-tts/issues/198)
- [LEMAS paper](https://arxiv.org/abs/2601.04233)
- [LEMAS training dataset card](https://huggingface.co/datasets/LEMAS-Project/LEMAS-Dataset-train)
- [LEMAS evaluation dataset card](https://huggingface.co/datasets/LEMAS-Project/LEMAS-Dataset-eval)
- [GigaSpeech2 dataset card](https://huggingface.co/datasets/speechcolab/gigaspeech2)
- [YODAS dataset card](https://huggingface.co/datasets/espnet/yodas)
- `pocket_tts/models/flow_lm.py`
- `pocket_tts/models/tts_model.py`
- `pocket_tts/models/mimi.py`
- `pocket_tts/conditioners/text.py`
- `pocket_tts/config/*.yaml`
