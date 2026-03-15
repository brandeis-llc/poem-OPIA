# Pointwise Mutual Information (PMI) Trigger Detection

This module implements a PMI-based baseline for trigger detection that uses external corpus training and OpenPI metadata as clue tokens.

## Overview

The PMI model works by:
1. Training on large external web corpora (not silver data)
2. Building co-occurrence statistics with parameterized context windows
3. Using OpenPI metadata (entity/before/after/attr) as clue tokens
4. Calculating PMI between sentence words and clue tokens
5. Selecting the word with highest aggregated PMI score as the trigger

## Key Features

- **External Corpus Training**: Uses web document corpora instead of evaluation data
- **Flexible Input**: Supports individual text files or zip archives containing multiple .txt files
- **Lemmatization**: Consistent lemmatization with spaCy for training and inference
- **Token Length Filtering**: Configurable minimum token length to exclude short/uninformative tokens
- **NPZ Serialization**: Efficient sparse matrix storage for trained models
- **OpenPI Integration**: Leverages OpenPI metadata fields as semantic clues
- **Parameterized Context**: Configurable context window sizes

## Technical Implementation

### Model Architecture
- **Vocabulary**: Lemma-to-integer mapping for consistent indexing
- **Occurrence Counts**: Single lemma frequency counts (sparse vector)
- **Co-occurrence Matrix**: Sparse matrix of lemma pair counts within context windows
- **PMI Calculation**: Pointwise mutual information between words and clue tokens

### File Format
Models are saved as two files:
- `model_name.npz`: Sparse co-occurrence matrix (SciPy format)
- `model_name.json`: Metadata including vocabulary mappings and counts

## Usage

### Training (Standalone Script)

Training is performed using the standalone `train.py` script.

**With individual text files:**
```bash
python -m trigger_detection.prediction.pmi.train \
    --corpus-paths /path/to/corpus1.txt /path/to/corpus2.txt \
    --output-path trigger_detection/prediction/pmi/models/pmi-custom-win5-frq5-min2 \
    --context-window 5 \
    --min-frequency 5
```

**With a zip file containing multiple .txt files:**
```bash
python -m trigger_detection.prediction.pmi.train \
    --corpus-paths /path/to/corpus_collection.zip \
    --output-path trigger_detection/prediction/pmi/models/pmi-custom-win5-frq5-min2
```

### Evaluation (Unified CLI)

Evaluation is performed using the centralized `evaluate.py` script.

```bash
python -m trigger_detection.prediction.evaluate --pipeline pmi \
    --silver-data res/data/01_silver_standard/data.jsonl
```

To use a custom-trained PMI model, use the `--model-path` argument:

```bash
python -m trigger_detection.prediction.evaluate --pipeline pmi \
    --silver-data res/data/01_silver_standard/data.jsonl \
    --model-path trigger_detection/prediction/pmi/models/pmi-custom-win5-frq5-min2
```

### Programmatic Usage

```python
from trigger_detection.prediction.pmi import Predictor
from pathlib import Path

# Load the default pre-trained model
model = Predictor.from_default_model()

# Make a prediction
sentence = "The water started to boil in the kettle."
predictions = model.predict(sentence)

# Load a custom-trained model
custom_model = Predictor()
custom_model.load_model(Path("path/to/your/model"))
custom_predictions = custom_model.predict(sentence)
```

### Model File Structure

The PMI package follows the naming convention: `PREAMBLE-TEXTSOURCE_WINSIZE-MINFREQ-MINTOKENLENGTH`

Current pre-trained model:
- `pmi-coca_web_ywv-win5-frq5-min2.npz` - Sparse co-occurrence matrix
- `pmi-coca_web_ywv-win5-frq5-min2.json` - Vocabulary and metadata

Where:
- `pmi` = Model type (Pointwise Mutual Information)
- `coca_web_ywv` = Text source (Corpus of Contemporary American - Web, Years/Words/Variety)
- `win5` = Context window size of 5
- `frq5` = Minimum frequency threshold of 5
- `min2` = Minimum token length of 2

### Training New Models

**With individual text files:**
```bash
python -m trigger_detection.prediction.pmi.train_pmi \
    --corpus-paths /path/to/corpus1.txt /path/to/corpus2.txt \
    --output-path trigger_detection/prediction/pmi/models/pmi-custom_corpus-win7-frq10-min3 \
    --context-window 7 \
    --min-frequency 10 \
    --min-token-length 3
```

**With zip file containing multiple .txt files:**
```bash
python -m trigger_detection.prediction.pmi.train_pmi \
    --corpus-paths /path/to/corpus_collection.zip \
    --output-path trigger_detection/prediction/pmi/models/pmi-custom_corpus-win7-frq10-min3 \
    --context-window 7 \
    --min-frequency 10 \
    --min-token-length 3
```

## Dependencies

- `numpy`: Numerical computations and array operations
- `scipy`: Sparse matrix operations and NPZ serialization
- `spacy`: Lemmatization and text processing
- `collections`: Counter for frequency counting

## Performance Considerations

- **Memory Usage**: Sparse matrices scale with vocabulary size squared
- **Training Time**: Scales linearly with corpus size and context window
- **Inference Speed**: Fast dictionary lookups and matrix operations
- **Storage**: NPZ format provides efficient compression for sparse data

## Output Format

The PMI pipeline outputs predictions in a standardized JSON format:

```json
{
  "model_name": "PointwiseMutualInformation",
  "model_path": "trigger_detection/prediction/pmi/models/pmi-coca_web_ywv-win5-frq5-min2",
  "silver_data_path": "res/data/01_silver_standard/data.jsonl",
  "total_examples": 655,
  "predictions_made": 655,
  "predictions": [
    {
      "doc_id": 11,
      "step_id": 2,
      "sentence": "Add all the ingredients to a food processor.",
      "predictions": [
        {
          "text": "ingredients",
          "start": 12,
          "end": 23,
          "confidence": 2.91,
          "model": "PMI"
        }
      ]
    }
  ]
}
```

This format is compatible with the general evaluation framework and can be used by other prediction models.

## Evaluation Integration

The PMI model integrates with the evaluation framework:
```python
from trigger_detection.prediction.evaluator import Evaluator

evaluator = Evaluator()
result = evaluator.evaluate_model(
    model=model,
    silver_data_path=Path("silver_data.jsonl")
)
```

## Implementation Notes

1. **Context Windows**: Symmetric windows around each token (e.g., window=5 means ±5 tokens)
2. **Frequency Filtering**: Removes rare lemmas to reduce noise and memory usage  
3. **PMI Aggregation**: Uses mean aggregation across all clue tokens
4. **Lemma Normalization**: Lowercase lemmas for consistent matching
5. **Missing Data**: Returns empty predictions when no clue tokens available

## Future Enhancements

- **Positive PMI (PPMI)**: Filter negative PMI values
- **PMI Variants**: Implement normalized PMI or other variants
- **Batch Processing**: Add batch prediction capabilities
- **Context Weighting**: Weight co-occurrences by distance
- **Smoothing**: Add smoothing techniques for rare events