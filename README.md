# poem-OPIA: Inverse Annotation of Event Triggers for OpenPI

Code and data for the paper:

> Kyeongmin Rim and James Pustejovsky. 2026.
> *Missing Links: LLM-Augmentation of Event Triggers of State Changes in the OpenPI Dataset.*
> In Proceedings of the 16th Language Resources and Evaluation Conference (LREC 2026).

## Overview

This repository provides the **inverse annotation** pipeline for augmenting the OpenPI procedural-text dataset with event trigger annotations.
The pipeline uses LLMs to generate candidate trigger words for state-change tuples, then filters and merges the outputs into a silver-standard dataset.
For benchmarking, the repository ships six trigger-prediction baselines — PMI, EVITA, VerbNet, fine-tuned RoBERTa, prompted LLM, and fine-tuned T5.

## Repository Contents

```
data/
  silver_standard.jsonl          515 silver-standard trigger annotations
  validation/                    Human validation study data
    validation_input.jsonl       452 precomputed annotation units
    annotator_A.json             annotator A responses
    annotator_B.json             annotator B responses
trigger_detection/
  generation/                    Inverse annotation pipeline
  prediction/                    Baseline models (PMI, EVITA, VerbNet, RoBERTa, LLM, T5)
  validation/                    Validation app, IAA scripts, and GUIDELINES.md
  tests/                         Unit tests
utils/                           Shared utilities (data loaders, models, LLM providers)
```

## External Data Setup

### OpenPI Dataset (required for generation pipeline)

```bash
git clone https://github.com/allenai/openpi-dataset.git external/openpi-dataset
```

Or set the environment variable:

```bash
export OPENPI_DATASET_PATH=/path/to/openpi-dataset
```

### MAVEN Event Detection (required for RoBERTa fine-tuning)

Download from [THU-KEG/MAVEN-dataset](https://github.com/THU-KEG/MAVEN-dataset) and place in `external/MAVEN-Event-Detection/`, or set:

```bash
export MAVEN_DATASET_PATH=/path/to/MAVEN-Event-Detection
```

## Quick Start

The silver dataset at `data/silver_standard.jsonl` is line-delimited JSON; each example carries `doc_id`, `step_id`, `sentence`, `span`, `predicted_trigger`, and related fields.

Entry points (each accepts `--help` for flags and defaults):

- `python -m trigger_detection.prediction.evaluator` — run a baseline (PMI, EVITA, VerbNet, RoBERTa, LLM, T5) against the silver standard
- `python -m trigger_detection.validation.app` — Flask annotation tool used in the validation study
- `python -m trigger_detection.validation.compute_iaa` — recompute inter-annotator agreement

## Trained Models

Two trained artifacts are part of the release *(upload pending — file sizes exceed GitHub's limit, hosting location TBD)*:

- `roberta-base` fine-tuned on MAVEN event detection — load via `trigger_detection.prediction.bertlike.Predictor`
- PMI co-occurrence model (`pmi-coca_web_ywv-win5-frq5-min2.npz`) used by `trigger_detection.prediction.pmi`

## Human Validation Study

`data/validation/` contains the inputs and per-annotator responses; the annotator-facing guidelines and analysis tooling live at `trigger_detection/validation/`.
See `trigger_detection/validation/README.md` for the annotation protocol, the Flask-based annotation tool, and IAA results.

## License

MIT License. See [LICENSE](LICENSE).

