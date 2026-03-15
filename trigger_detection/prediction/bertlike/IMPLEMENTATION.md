# BERTlike Event Trigger Detection - Implementation

## Overview

Transformer-based event trigger detection using fine-tuned RoBERTa/BERT models:
- **Training:** MAVEN dataset (118,732 events, Wikipedia general domain)
- **Evaluation:** Zero-shot transfer to cooking instructions (655 examples)
- **Approach:** BIO sequence labeling for token classification
- **Models:** RoBERTa-base (primary), RoBERTa-large, BERT-base

**Key Strategy:** Train on large-scale Wikipedia events (MAVEN), evaluate on cooking domain to assess zero-shot domain transfer capabilities.

## MAVEN Dataset

**Citation:** Wang et al. (2020) - *MAVEN: A Massive General Domain Event Detection Dataset*, EMNLP 2020
- **Paper:** https://aclanthology.org/2020.emnlp-main.129/
- **GitHub:** https://github.com/THU-KEG/MAVEN-dataset

**Dataset Statistics:**
- 4,480 Wikipedia documents, 118,732 event mentions, 168 event types
- Splits: Train (2,913 docs, 73,939 events), Valid (710 docs, 17,780 events), Test (857 docs, 20,557 events)
- License: MIT

**Download:**
- **Location:** `res/data/MAVEN-Event-Detection/` (manually downloaded)
- **Source:** https://drive.google.com/drive/folders/19Q0lqJE6A98OLnRqQVhbX3e6rG4BVGn8
- **Files:** train.jsonl (61.9MB), valid.jsonl (15.2MB), test.jsonl (15.7MB)

**Data Format (JSONL):**
```json
{
  "id": "doc_id",
  "title": "Wikipedia article title",
  "content": [{"sentence": "text", "tokens": ["word", "list"]}],
  "events": [{
    "type": "Catastrophe",
    "mention": [{
      "trigger_word": "earthquake",
      "sent_id": 0,
      "offset": [3, 4]  // Token indices [start, end) - NOT character offsets
    }]
  }]
}
```

**Why MAVEN?**
- ✅ Large-scale (118K events vs ACE 5.3K, TimeBank 7.9K)
- ✅ Free MIT license (vs proprietary ACE)
- ✅ General domain Wikipedia (better transfer potential than news)
- ✅ Modern, well-documented, transformer-compatible

## Setup & Installation

**Required Packages:**
```bash
pip install torch transformers scikit-learn tqdm
```

**Verify Data Pipeline:**
```bash
python trigger_detection/tests/test_bertlike_data.py  # All 11 tests should pass
```

**Directory Structure:**
```
trigger_detection/prediction/bertlike/
├── __init__.py           # Contains the Predictor class
├── train.py            # Standalone training script
├── data_processor.py     # MAVEN -> BIO conversion
├── config.py             # Hyperparameters
└── IMPLEMENTATION.md     # This file
```

## Implementation Plan

### Phase 1: Data Processing ✅ COMPLETE

**Tasks:**
- [x] MAVEN data loader (32,431 sentence examples from train split)
- [x] Token-based offset parsing `[start_token, end_token)`
- [x] BIO tagging conversion (O, B-TRIGGER, I-TRIGGER)
- [x] RoBERTa subword alignment with `create_tokenizer_alignment()`
- [x] Test suite (11 tests passing ✅)

**BIO Tagging Example:**
```
Sentence: "The earthquake and tsunami occurred..."
Tokens:   ["The", "earthquake", "and", "tsunami", "occurred", ...]
BIO:      ["O",   "B-TRIGGER",  "O",   "B-TRIGGER", "B-TRIGGER", ...]
```

**RoBERTa Alignment Strategy:**
- Subword tokenization: `"earthquake"` → `["earth", "##quake"]`
- Label mapping: `B-TRIGGER` → `["B-TRIGGER", "I-TRIGGER"]`
- Special tokens (`<s>`, `</s>`) → `-100` (ignored in loss)

### Phase 2: Training Implementation ✅ COMPLETE

**Tasks:**
- [x] Complete `BIODataset.__getitem__()` with tokenization (uses `create_tokenizer_alignment()`)
- [x] Implement `train_model()` using HuggingFace Trainer API
- [x] Configure hyperparameters (lr=2e-5, batch=16, epochs=3, warmup=0.1)
- [x] Add validation metrics (F1/precision/recall) with weighted averaging

**Training Configuration:**
- Model: RoBERTa-base (125M params, 3 labels: O/B-TRIGGER/I-TRIGGER)
- Dataset: MAVEN (32,431 train / 8,042 valid sentences)
- Batch size: 16, Learning rate: 2e-5, Epochs: 3
- Loss: CrossEntropyLoss with `-100` masking for special tokens
- Device: CUDA (GPU) with FP16 mixed precision

**Validation Metrics:**
- **Evaluation level:** Token-level BIO classification (not span-level)
- **Method:** sklearn `precision_recall_fscore_support` with weighted averaging
- **What it measures:** % of tokens correctly classified as O, B-TRIGGER, or I-TRIGGER
- **Important:** This is in-domain (Wikipedia→Wikipedia), NOT zero-shot cooking domain

### Phase 3: Model Wrapper & Integration ✅ COMPLETE

**Tasks:**
- [x] Implement `Predictor.predict(sentence) -> List[Span]`
- [x] BIO → Span reconstruction (handle B-TRIGGER/I-TRIGGER sequences)
- [x] CLI integration using the centralized evaluator script

**Implementation Details:**
- **`Predictor.predict()`**: Tokenizes sentence, runs model inference, converts BIO predictions to character-level spans.
- **BIO to Span conversion**: `_convert_bio_to_spans()` handles B-TRIGGER/I-TRIGGER sequences with proper boundary tracking.
- **API alignment**: The `Predictor` class implements the standard `PredictionModel` interface.

### Phase 4: Evaluation & Testing ✅ COMPLETE

**Tasks:**
- [x] Zero-shot evaluation on cooking domain (655 examples)
- [x] Calculate metrics (F1/precision/recall/IoU)
- [x] Compare with baselines: EVITA (36.91% F1), PMI (11.45% F1)
- [x] Generate standardized output (JSON/CSV/Markdown)

**Implementation Details:**
- **Evaluator integration**: Uses shared `Evaluator` class for consistent metrics across all models
- **Output files**:
  - `*.predictions.json` - per-example predictions with doc_id, sentence, spans
  - `*.scoring.csv` - tabular format for manual review
  - `*.report.md` - formatted evaluation report with all metrics
- **Metrics**: Exact match F1/precision/recall, IoU average, overlap accuracy
- **Ready to run**: Full evaluation pipeline implemented, awaiting results from trained model

### Phase 5: Documentation & Analysis

**Tasks:**
- [ ] Document final results in this file
- [ ] Error analysis (domain transfer challenges)
- [ ] Performance comparison (BERTlike vs EVITA vs PMI)
- [ ] Research insights (Wikipedia→cooking transfer effectiveness)

## Technical Architecture

### Model Components

**Base Model:** RoBERTa-base (125M params) or variants
- Pre-trained transformer encoder
- Token classification head (768 → 3 labels)
- Fine-tuned on MAVEN dataset

**Forward Pass:**
```
Input sentence → RoBERTa tokenizer → Subword tokens
             → Encoder (contextual embeddings)
             → Linear classifier → Logits (O/B-TRIGGER/I-TRIGGER)
             → Span reconstruction → Character-based spans
```

### Model Variants

| Model | Params | Layers | Memory | Training Time | Use Case |
|-------|--------|--------|---------|---------------|----------|
| **roberta-base** | 125M | 12 | ~8GB | ~3h | Default (speed/accuracy balance) |
| **roberta-large** | 355M | 24 | ~16GB | ~6-8h | High performance |
| **bert-base** | 110M | 12 | ~8GB | ~3h | Baseline comparison |

### Span Reconstruction Algorithm

**BIO to Character Spans:**
```python
def bio_to_spans(tokens, bio_labels, char_offsets):
    spans = []
    current = None

    for token, label, (start, end) in zip(tokens, bio_labels, char_offsets):
        if label == "B-TRIGGER":
            if current: spans.append(current)
            current = Span(start=start, end=end, text=token)
        elif label == "I-TRIGGER" and current:
            current.end = end
            current.text += f" {token}"
        else:  # "O"
            if current: spans.append(current)
            current = None

    if current: spans.append(current)
    return spans
```

**Example:**
```
BIO:      ["B-TRIGGER", "I-TRIGGER", "O", "B-TRIGGER"]
Tokens:   ["started", "to", "the", "boiling"]
Offsets:  [(0,7), (8,10), (11,14), (15,22)]
Result:   [Span(0,10,"started to"), Span(15,22,"boiling")]
```

## Training Results (October 2025)

### MAVEN Fine-tuning - RoBERTa-base

**Training Configuration:**
- Model: `roberta-base` (125M parameters)
- Training data: 32,431 MAVEN sentences (Wikipedia domain)
- Validation data: 8,042 MAVEN sentences
- Epochs: 3
- Batch size: 16
- Learning rate: 2e-5
- Device: CUDA (GPU with FP16 mixed precision)

**Training Metrics:**
```
Epoch: 3.0
Train loss: 0.119
Train runtime: 13m 22s
Train samples/second: 121.3
Total FLOPs: 2,905,480 GF
```

**Validation Metrics (Token-level BIO):**
```
F1 Score:     95.91%
Precision:    95.95%
Recall:       95.91%
Eval runtime: 13.35s
Eval samples/second: 602.2
```

**Model Output:** `models/roberta-maven-ft/`

**Important Notes:**
- These metrics are **token-level BIO classification** on MAVEN validation (Wikipedia domain)
- This is **in-domain evaluation**, NOT the target zero-shot cooking domain performance
- Expected cooking domain F1: 50-65% (much lower due to domain transfer gap)
- For comparable results with EVITA/PMI, need span-level evaluation on cooking data (Phase 4)

### Evaluation Methodology Comparison

**Training Validation (Token-level BIO):**
- **Dataset:** MAVEN validation set (8,042 Wikipedia sentences)
- **Metric:** Token classification accuracy (O, B-TRIGGER, I-TRIGGER)
- **Method:** `sklearn.precision_recall_fscore_support(average='weighted')`
- **Result:** 95.91% F1
- **What it measures:** % of individual tokens correctly classified
- **Domain:** In-domain (Wikipedia → Wikipedia)

**Target Evaluation (Span-level, zero-shot):**
- **Dataset:** Silver standard cooking instructions (655 examples)
- **Metric:** Span-level exact match F1
- **Method:** Character position exact match (same as EVITA/PMI evaluation)
- **Expected:** 50-65% F1 (target to beat EVITA 36.91%)
- **What it measures:** % of complete trigger spans with exact character boundaries
- **Domain:** Zero-shot transfer (Wikipedia → Cooking)

**Why the difference?**
1. **Granularity:** Token-level (easier) vs span-level (harder)
2. **Domain:** Same domain vs domain transfer
3. **Boundary precision:** Approximate (token) vs exact (character positions)

## Current Status (October 2025)

**✅ Phase 1:** Data processing complete (32K examples, 11 tests passing)
**✅ Phase 2:** Training complete (95.91% token-level F1 on MAVEN validation)
**✅ Phase 3:** Model wrapper & integration complete (API aligned with EVITA/PMI)
**✅ Phase 4:** Evaluation pipeline complete (ready to run on trained model)
**📋 Phase 5:** Documentation & analysis (awaiting evaluation results)

## Usage

### Training (Standalone Script)

Training is performed using the standalone `train.py` script.

**Full training on MAVEN dataset:**
```bash
python -m trigger_detection.prediction.bertlike.train \
    --model-name roberta-base \
    --output-dir models/bertlike/roberta-maven-ft
```

**Test training with limited samples:**
```bash
python -m trigger_detection.prediction.bertlike.train \
    --model-name roberta-base \
    --max-samples 1000 \
    --output-dir models/bertlike/roberta-test
```

### Evaluation (Unified CLI)

Evaluation is performed using the centralized `evaluate.py` script.

**Zero-shot evaluation on cooking domain:**
```bash
python -m trigger_detection.prediction.evaluate --pipeline bertlike \
    --model-path models/bertlike/roberta-maven-ft \
    --silver-data res/data/01_silver_standard/data.jsonl
```

**Output Files:**
- `bertlike_<dataset>_<timestamp>.predictions.json` - Detailed predictions per example
- `bertlike_<dataset>_<timestamp>.scoring.csv` - Tabular scoring results
- `bertlike_<dataset>_<timestamp>.report.md` - Formatted evaluation report

## Expected Results

**Performance Targets:**
- MAVEN test set: F1 > 0.70
- Cooking domain (zero-shot): F1 0.50-0.65
- Target: Beat EVITA (36.91%) and PMI (11.45%)

**Baseline Comparison:**
| Model | F1 Target | Approach | Domain Transfer |
|-------|-----------|----------|-----------------|
| **BERTlike** | 0.50-0.65 | Neural (transformer) | Wikipedia→Cooking |
| **EVITA** | 0.37 | Rule-based | News→Cooking |
| **PMI** | 0.11 | Statistical | General→Cooking |

## Troubleshooting

**Out of Memory (OOM):**
- Reduce `batch_size` (try 8, 4, or 2)
- Use `gradient_accumulation_steps` to maintain effective batch size
- Switch to `roberta-base` from `roberta-large`
- Reduce `max_length` (256 or 128 instead of 512)
- Enable `model.gradient_checkpointing_enable()`

**Slow Training:**
- Increase `batch_size` if memory allows
- Use `fp16=True` for mixed precision
- Enable `dataloader_num_workers=4`

**Poor Cooking Domain Performance (F1 < 0.40):**
- Check MAVEN validation F1 (should be >0.70)
- Analyze precision vs recall trade-offs
- Review error patterns manually
- Compare with EVITA baseline (36.91%)

## Final Results (October 2025)

### Zero-Shot Cooking Domain Evaluation

**Model:** RoBERTa-base fine-tuned on MAVEN (32,431 Wikipedia sentences)
**Evaluation Dataset:** Silver standard cooking instructions (655 examples)
**Evaluation Date:** October 4, 2025

**Performance Metrics:**
- **Exact Match F1:** 38.78% (↑1.87pp vs EVITA baseline)
- **Precision:** 28.86% (lower than EVITA's 26.90%)
- **Recall:** 59.08% (comparable to EVITA's 58.78%)
- **Overlap Accuracy:** 59.69%

**Prediction Statistics:**
- True Positives: 387
- False Positives: 954 (2.5× ratio indicating over-prediction)
- False Negatives: 268

### Performance Comparison

| Model | F1 Score | Precision | Recall | Approach | Training Domain |
|-------|----------|-----------|--------|----------|-----------------|
| **BERTlike** | **38.78%** | 28.86% | 59.08% | Neural (transformer) | Wikipedia (MAVEN) |
| **EVITA** | 36.91% | 26.90% | 58.78% | Rule-based | News (TimeML) |
| **PMI** | 11.45% | - | - | Statistical | General (COCA) |

### Key Findings

**Success:** BERTlike achieves the highest F1 score (38.78%), demonstrating that transformer models fine-tuned on large-scale Wikipedia event data can successfully transfer to procedural cooking instructions, outperforming both rule-based (EVITA) and statistical (PMI) baselines.

**Challenge:** The model exhibits high recall (59.08%) but low precision (28.86%), with 954 false positives versus 387 true positives. This over-prediction pattern suggests the model learns to identify event-like constructions broadly but struggles with the specific precision required for cooking domain triggers, likely due to domain shift from Wikipedia's diverse event types to cooking's specialized action vocabulary.

**Domain Transfer:** Zero-shot transfer from Wikipedia→cooking proves viable but imperfect. While the model successfully identifies 59% of cooking triggers without domain-specific training, the 2.5× false positive ratio indicates that MAVEN's 168 general event types don't perfectly align with procedural cooking actions, suggesting future work could benefit from domain adaptation or cooking-specific fine-tuning to improve precision while maintaining recall.

---

**Status:** Implementation complete, evaluation finished (October 2025)
