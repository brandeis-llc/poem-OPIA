# VerbNet Parser (VNP) Event Trigger Detection - Implementation

## Overview

VerbNet-based event trigger detection using semantic frame parsing for cooking instructions:
- **Parser:** VerbNet Semantic Parser (jgung/verbnet-parser)
- **Evaluation:** Zero-shot application to cooking domain (655 examples)
- **Approach:** Semantic role labeling with VerbNet frame semantics
- **Integration:** HTTP API service (localhost:8372)

**Key Strategy:** Use VerbNet's rich semantic frames and role structures to identify event predicates in procedural cooking instructions, leveraging linguistic knowledge about verb meanings and argument structures.

## VerbNet Semantic Parser

**Citation:** Gung, James (2021) - *Predicate Representations and Polysemy in VerbNet Semantic Parsing*, IWCS 2021
- **Paper:** https://aclanthology.org/2021.iwcs-1.6/
- **GitHub:** https://github.com/jgung/verbnet-parser
- **Demo:** http://verbnet-semantic-parser.appspot.com/

**VerbNet Resource:**
- **Coverage:** ~6,300 verbs organized into ~280 classes
- **Semantic Roles:** Agent, Patient, Theme, Instrument, Location, etc.
- **Frame Semantics:** Event structures with argument roles and constraints
- **Domain:** General English verbs (includes cooking actions)

**Parser Features:**
- VerbNet class prediction from sentence context
- PropBank-style semantic role labeling
- Frame alignment to VerbNet semantic structures
- Event extraction from predicate-argument structures

## HTTP API Integration

**Service Configuration:**
- **Endpoint:** `http://localhost:8372/predict/semantics`
- **Method:** GET
- **Parameter:** `utterance` (URL-encoded sentence)
- **Response Format:** JSON with tokens, props, and semantic roles

**Example Request:**
```bash
curl -s "http://localhost:8372/predict/semantics?utterance=Heat%20the%20water"
```

**Example Response Format (JSON):**
```json
{
  "tokens": [
    {
      "index": 0,
      "isPredicate": true,
      "label": "45.4",
      "start": 0,
      "end": 0,
      "text": "Heat",
      ...
    },
    {
      "index": 0,
      "isPredicate": false,
      "start": 1,
      "end": 1,
      "text": "the water .",
      ...
    }
  ],
  "props": [
    {
      "sense": "other_cos-45.4",
      "events": [...],
      "spans": [...]
    }
  ]
}
```

**Trigger Extraction Strategy:**
1. Parse JSON response
2. Find token(s) where `isPredicate: true`
3. Extract predicate `text` and token position (`start`, `end`)
4. Map token indices to character positions in original sentence
5. Return as `Span` object with character-level positions

## Setup & Installation

**Required Packages:**
```bash
pip install requests
```

**Service Requirements:**
- VerbNet parser HTTP service running at `localhost:8372`
- Service must be started before running evaluation
- Health check endpoint: `/predict/semantics?utterance=test`

**Directory Structure:**
```
trigger_detection/prediction/vnp/
├── __init__.py                 # Contains the Predictor class
└── IMPLEMENTATION.md           # This file
```

## Implementation Plan

### Phase 1: Model Wrapper Implementation ✅ COMPLETE

**Tasks:**
- [x] Implement `VNPModel(PredictionModel)` class
- [x] HTTP client for API requests to localhost:8372
- [x] VerbNet semantic output parser
- [x] Event predicate extraction logic
- [x] Span mapping from predicate to character positions
- [x] Error handling for connection/parse failures

**VerbNet Output Parsing:**
```python
# Input: "Take In[EVENT(E1 = VnClassXml(verbNetId=eat-39.1)), Agent(A0[John]), Patient(A1[an apple])]"
# Extract: VerbNet class "eat-39.1"
# Map to: surface verb in sentence ("ate")
# Return: Span(start=5, end=8, text="ate", confidence=1.0)
```

### Phase 2: CLI Integration ✅ COMPLETE

**Tasks:**
- [x] Implement `evaluate` command (matching EVITA/PMI/BERTlike pattern)
- [x] Service health check before processing
- [x] Integration with shared `Evaluator` framework
- [x] Output generation (predictions.json, scoring.csv, report.md)
- [x] Standardized output path configuration

### Phase 3: Evaluation & Testing ✅ COMPLETE

**Tasks:**
- [x] Test VNP model on cooking domain (655 examples)
- [x] Calculate metrics (F1/precision/recall/IoU)
- [x] Compare with baselines: BERTlike (38.78%), EVITA (36.91%), PMI (11.45%)
- [x] Generate standardized output files

### Phase 4: Documentation & Analysis ✅ COMPLETE

**Tasks:**
- [x] Document final results in this file
- [x] Error analysis (VerbNet coverage gaps for cooking verbs)
- [x] Performance comparison (VNP vs other approaches)
- [x] Research insights (frame semantics vs other approaches)

## Technical Architecture

### Model Components

**VNP Model:**
- HTTP client (requests library)
- VerbNet semantic output parser
- Predicate-to-span mapper
- Error handling and fallback logic

**Processing Flow:**
```
Input sentence → HTTP GET request → VerbNet parser service
             → Semantic parse response → EVENT extraction
             → Predicate identification → Character span mapping
             → Span object with confidence
```

### Trigger Extraction Strategy

**VerbNet Frame Analysis:**
1. **Event identification:** Locate EVENT() tag in semantic output
2. **Class mapping:** Extract VerbNet class ID (e.g., "cook-45.3")
3. **Verb lookup:** Find corresponding verb in VerbNet lexicon
4. **Surface matching:** Match verb lemma to surface form in sentence
5. **Span creation:** Create Span with character positions

**Example Mapping:**
```
Sentence: "Heat the water to boiling."
VerbNet Parse: "Heat[EVENT(E1 = heat-45.3), Agent(A0[you]), Patient(A1[the water])]"
VerbNet Class: heat-45.3
Surface Verb: "Heat"
Output: Span(0, 4, "Heat", confidence=1.0)
```

### Error Handling

**Connection Errors:**
- HTTP timeout → Empty predictions with warning
- Connection refused → Raise clear error message
- Invalid response → Log error, return empty predictions

**Parse Errors:**
- Malformed semantic output → Empty predictions
- Missing EVENT tag → Empty predictions
- Unmatchable predicate → Empty predictions

**Fallback Strategy:**
- Graceful degradation to empty predictions
- Log all errors for debugging
- Continue processing remaining sentences

## Expected Results

**Performance Targets:**
- **Baseline comparison:** Target F1 > 36.91% (EVITA) or 38.78% (BERTlike)
- **VerbNet coverage:** Expect good coverage of cooking verbs (boil, heat, mix, etc.)
- **Precision hypothesis:** Higher precision than BERTlike due to linguistic constraints
- **Recall hypothesis:** May miss some events if VerbNet coverage gaps exist

**Baseline Comparison:**
| Model | F1 Target | Precision | Recall | Approach | Knowledge Source |
|-------|-----------|-----------|--------|----------|------------------|
| **VNP** | 35-45% | 40-50%? | 50-60%? | Frame semantics | VerbNet lexicon |
| **BERTlike** | 38.78% | 28.86% | 59.08% | Neural | MAVEN (Wikipedia) |
| **EVITA** | 36.91% | 26.90% | 58.78% | Rule-based | TimeML rules |
| **PMI** | 11.45% | - | - | Statistical | COCA corpus |

**Hypotheses:**
1. **VerbNet coverage:** Strong coverage of cooking verbs (cook, heat, boil, mix, etc.)
2. **Precision advantage:** Frame semantics may provide clearer event boundaries
3. **Recall challenge:** May miss metaphorical or domain-specific usage
4. **Domain fit:** Procedural instructions should align well with VerbNet's action-oriented frames

## Usage

### Evaluation (Unified CLI)

Evaluation is performed using the centralized `evaluate.py` script.

**Prerequisite:** Ensure the VerbNet parser HTTP service is running.
```bash
# Test service availability (should return JSON)
curl -s "http://localhost:8372/predict/semantics?utterance=test"
```

**Run evaluation:**
```bash
python -m trigger_detection.prediction.evaluate --pipeline vnp \
    --silver-data res/data/01_silver_standard/data.jsonl
```

To use a different API endpoint, use the `--api-url` argument:
```bash
python -m trigger_detection.prediction.evaluate --pipeline vnp \
    --api-url http://custom-vnp-host:8000 \
    --silver-data res/data/01_silver_standard/data.jsonl
```

**Output Files:**
- `vnp_<dataset>_<timestamp>.predictions.json` - Detailed predictions per example
- `vnp_<dataset>_<timestamp>.scoring.csv` - Tabular scoring results
- `vnp_<dataset>_<timestamp>.report.md` - Formatted evaluation report

## Troubleshooting

**Service Connection Issues:**
- Verify service is running: `curl localhost:8372/predict/semantics?utterance=test`
- Check port 8372 is not blocked by firewall
- Ensure VerbNet parser Docker/service is properly started

**Poor Performance (F1 < 0.30):**
- Check VerbNet coverage for cooking domain verbs
- Analyze parse failures and malformed outputs
- Review predicate-to-span mapping accuracy
- Compare with EVITA/BERTlike error patterns

**Parse Failures:**
- Review VerbNet semantic output format
- Check for API changes in parser version
- Validate URL encoding of sentences
- Examine log files for detailed errors

## Final Results (October 2025)

### Zero-Shot Cooking Domain Evaluation

**Model:** VerbNet semantic parser (jgung/verbnet-parser)
**Evaluation Dataset:** Silver standard cooking instructions (655 examples)
**Evaluation Date:** October 4, 2025

**Performance Metrics:**
- **Exact Match F1:** 33.09% (↓3.82pp vs EVITA, ↓5.69pp vs BERTlike)
- **Precision:** 24.22% (lowest among all baselines)
- **Recall:** 52.21% (comparable to EVITA/BERTlike)
- **Overlap Accuracy:** 54.35%

**Prediction Statistics:**
- True Positives: 342
- False Positives: 1070 (3.1× ratio indicating severe over-prediction)
- False Negatives: 313

### Performance Comparison

| Model | F1 Score | Precision | Recall | Approach | Knowledge Source |
|-------|----------|-----------|--------|----------|------------------|
| **BERTlike** | 38.78% | 28.86% | 59.08% | Neural (transformer) | MAVEN (Wikipedia) |
| **EVITA** | 36.91% | 26.90% | 58.78% | Rule-based | TimeML (News) |
| **VNP** | **33.09%** | 24.22% | 52.21% | Frame semantics | VerbNet lexicon |
| **PMI** | 11.45% | - | - | Statistical | COCA corpus |

### Key Findings

**Underperformance:** VNP achieves 33.09% F1, ranking 3rd among the four baselines, falling short of both BERTlike (38.78%) and EVITA (36.91%). Despite VerbNet's rich semantic frames specifically designed for verb meaning representation, the frame-based approach does not outperform either learned (BERTlike) or rule-based (EVITA) methods for cooking trigger detection.

**Over-prediction Pattern:** The model exhibits the most severe over-prediction among all baselines, with 1070 false positives versus 342 true positives (3.1× ratio). This suggests the VerbNet parser identifies too many predicates as events, possibly because VerbNet's semantic frames capture a broader notion of predication than what constitutes an event trigger in the cooking domain. The low precision (24.22%) indicates that only 1 in 4 VNP predictions are correct.

**Frame Semantics Limitations:** While VerbNet provides sophisticated semantic role structures and verb class hierarchies, this linguistic richness does not translate to better trigger detection performance. The parser may be identifying all predicates in VerbNet frames (including states, properties, and auxiliary predicates) rather than just the primary event triggers. Additionally, the token-based predicate extraction strategy (finding `isPredicate: true` tokens) may be too simplistic for the structured semantic output VerbNet produces.

**Coverage vs Precision Trade-off:** VNP achieves reasonable recall (52.21%), finding about half of all cooking triggers, suggesting adequate VerbNet coverage of cooking domain verbs. However, the inability to distinguish primary event triggers from other predicate types results in poor precision, making the approach less suitable for practical trigger detection without additional filtering or post-processing.

---

**Status:** Implementation complete, evaluation finished (October 2025)
