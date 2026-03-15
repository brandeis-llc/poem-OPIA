"""
PMI model wrapper for the generic evaluation framework.
"""

import json
from collections import Counter
from pathlib import Path
from typing import List, Dict, Optional

import numpy as np
import spacy
from scipy.sparse import csr_matrix, save_npz, load_npz

from .. import PredictionModel, Span


class Predictor(PredictionModel):
    """
    Consolidated PMI model for training and prediction.
    """
    
    def __init__(self, name: str = "PointwiseMutualInformation"):
        super().__init__(name)
        self.nlp = None  # spaCy model for lemmatization
        self.lemma_to_id: Dict[str, int] = {}
        self.id_to_lemma: Dict[int, str] = {}
        self.lemma_counts: np.ndarray = None
        self.cooccurrence_matrix: csr_matrix = None
        self.total_tokens = 0
        self.context_window = 5
        self.min_token_length = 2
        self.trained = False

    def train(
        self, 
        corpus_paths: List[Path], 
        context_window: int = 5,
        min_frequency: int = 5,
        min_token_length: int = 2,
        model_save_path: Optional[Path] = None
    ):
        """Train the PMI model on external corpus data."""
        print(f"Training {self.name} model...")
        self.context_window = context_window
        self.min_token_length = min_token_length
        
        if self.nlp is None:
            print("Loading spaCy model...")
            self.nlp = spacy.load("en_core_web_sm")
        
        print("Processing corpus and building vocabulary...")
        lemma_counts = Counter()
        cooccurrence_pairs = Counter()
        total_processed = 0
        
        for corpus_path in corpus_paths:
            print(f"Processing {corpus_path}...")
            total_processed += self._process_corpus_file(
                corpus_path, lemma_counts, cooccurrence_pairs
            )
        
        print(f"Total documents processed: {total_processed}")
        print(f"Unique lemmas found: {len(lemma_counts)}")
        
        filtered_lemmas = {
            lemma: count for lemma, count in lemma_counts.items()
            if count >= min_frequency
        }
        print(f"Lemmas after frequency filtering: {len(filtered_lemmas)}")
        
        self.lemma_to_id = {lemma: i for i, lemma in enumerate(sorted(filtered_lemmas.keys()))}
        self.id_to_lemma = {i: lemma for lemma, i in self.lemma_to_id.items()}
        vocab_size = len(self.lemma_to_id)
        
        self.lemma_counts = np.zeros(vocab_size, dtype=np.int32)
        for lemma, count in filtered_lemmas.items():
            if lemma in self.lemma_to_id:
                self.lemma_counts[self.lemma_to_id[lemma]] = count
        
        print("Building co-occurrence matrix...")
        row_indices, col_indices, data = [], [], []
        for (lemma1, lemma2), count in cooccurrence_pairs.items():
            if lemma1 in self.lemma_to_id and lemma2 in self.lemma_to_id:
                id1, id2 = self.lemma_to_id[lemma1], self.lemma_to_id[lemma2]
                row_indices.append(id1)
                col_indices.append(id2)
                data.append(count)
        
        self.cooccurrence_matrix = csr_matrix(
            (data, (row_indices, col_indices)), 
            shape=(vocab_size, vocab_size)
        )
        
        self.total_tokens = sum(lemma_counts.values())
        self.trained = True
        
        print(f"Training complete!")
        if model_save_path:
            self.save_model(model_save_path)

    def predict(self, sentence: str, openpi_metadata: Dict = None) -> List[Span]:
        """Predict trigger spans using PMI-based scoring."""
        if not self.trained:
            raise ValueError("Model must be trained or loaded before prediction")

        if self.nlp is None: self.nlp = spacy.load("en_core_web_sm")

        clue_tokens = self._extract_clue_tokens(openpi_metadata or {})
        if not clue_tokens:
            # Fallback to default metadata if none provided
            clue_tokens = self._extract_clue_tokens(self._generate_default_metadata(sentence))

        doc = self.nlp(sentence)
        tokens_with_positions = []
        for token in doc:
            if (not token.is_punct and not token.is_space and 
                token.lemma_.strip() and 
                len(token.lemma_.strip()) >= self.min_token_length):
                tokens_with_positions.append((
                    token.lemma_.lower(), token.text, token.idx, token.idx + len(token.text)
                ))
        
        best_score = float('-inf')
        best_span = None
        
        for lemma, original_text, start, end in tokens_with_positions:
            if lemma in self.lemma_to_id:
                pmi_scores = [self._calculate_pmi(lemma, clue) for clue in clue_tokens if clue in self.lemma_to_id]
                if pmi_scores:
                    avg_pmi = np.mean(pmi_scores)
                    if avg_pmi > best_score:
                        best_score = avg_pmi
                        best_span = Span(start=start, end=end, text=original_text, confidence=float(avg_pmi))
        
        return [best_span] if best_span else []

    def _process_corpus_file(self, file_path: Path, lemma_counts: Counter, cooccurrence_pairs: Counter) -> int:
        """Process a single corpus file and update counts."""
        processed_docs = 0
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if not line: continue
                    
                    doc = self.nlp(line)
                    lemmas = [
                        token.lemma_.lower() for token in doc 
                        if (not token.is_punct and not token.is_space and 
                            token.lemma_.strip() and len(token.lemma_.strip()) >= self.min_token_length)
                    ]
                    
                    if len(lemmas) < 2: continue
                    
                    for lemma in lemmas: lemma_counts[lemma] += 1
                    
                    for i, lemma1 in enumerate(lemmas):
                        start = max(0, i - self.context_window)
                        end = min(len(lemmas), i + self.context_window + 1)
                        for j in range(start, end):
                            if i != j: cooccurrence_pairs[(lemma1, lemmas[j])] += 1
                    
                    processed_docs += 1
                    if processed_docs % 10000 == 0: print(f"  Processed {processed_docs} documents...")
        except Exception as e:
            print(f"Error processing {file_path}: {e}")
        return processed_docs

    def _calculate_pmi(self, lemma1: str, lemma2: str) -> float:
        """Calculate pointwise mutual information between two lemmas."""
        id1, id2 = self.lemma_to_id[lemma1], self.lemma_to_id[lemma2]
        cooccur_count = self.cooccurrence_matrix[id1, id2]
        if cooccur_count == 0: return 0.0
        
        p_joint = cooccur_count / self.total_tokens
        p_lemma1 = self.lemma_counts[id1] / self.total_tokens
        p_lemma2 = self.lemma_counts[id2] / self.total_tokens
        
        if p_joint > 0 and p_lemma1 > 0 and p_lemma2 > 0:
            return float(np.log(p_joint / (p_lemma1 * p_lemma2)))
        return 0.0

    def _extract_clue_tokens(self, metadata: Dict) -> List[str]:
        """Extract and lemmatize clue tokens from OpenPI metadata."""
        clue_tokens = set()
        for key in ['entity', 'before', 'after', 'attr']:
            if key in metadata and metadata[key]:
                doc = self.nlp(str(metadata[key]))
                for token in doc:
                    if (not token.is_punct and not token.is_space and 
                        token.lemma_.strip() and 
                        len(token.lemma_.strip()) >= self.min_token_length):
                        clue_tokens.add(token.lemma_.lower())
        return list(clue_tokens)

    def _generate_default_metadata(self, sentence: str) -> Dict:
        """Generate default action-focused metadata for PMI prediction."""
        return {
            "entity": "action process procedure technique",
            "before": "prepare start begin ready initial",
            "after": "complete done finish ready result final",
            "attr": "cooking food preparation method technique process"
        }

    def save_model(self, save_path: Path):
        """Save trained model to a .json and .npz file pair."""
        if not self.trained: raise ValueError("Model must be trained before saving")
        save_path.parent.mkdir(parents=True, exist_ok=True)
        
        matrix_path = save_path.with_suffix('.npz')
        save_npz(matrix_path, self.cooccurrence_matrix)
        
        metadata = {
            'lemma_to_id': self.lemma_to_id,
            'id_to_lemma': self.id_to_lemma,
            'lemma_counts': self.lemma_counts.tolist(),
            'total_tokens': self.total_tokens,
            'context_window': self.context_window,
            'min_token_length': self.min_token_length,
            'model_name': self.name
        }
        metadata_path = save_path.with_suffix('.json')
        with open(metadata_path, 'w', encoding='utf-8') as f:
            json.dump(metadata, f, indent=2)
        print(f"Model saved to {save_path} (matrix: {matrix_path}, metadata: {metadata_path})")

    def load_model(self, load_path: Path):
        """Load trained model from a .json and .npz file pair."""
        metadata_path = load_path.with_suffix('.json')
        with open(metadata_path, 'r', encoding='utf-8') as f:
            metadata = json.load(f)
        
        self.lemma_to_id = metadata['lemma_to_id']
        self.id_to_lemma = {int(k): v for k, v in metadata['id_to_lemma'].items()}
        self.lemma_counts = np.array(metadata['lemma_counts'], dtype=np.int32)
        self.total_tokens = metadata['total_tokens']
        self.context_window = metadata['context_window']
        self.min_token_length = metadata.get('min_token_length', 2)
        self.name = metadata.get('model_name', self.name)
        
        matrix_path = load_path.with_suffix('.npz')
        self.cooccurrence_matrix = load_npz(matrix_path)
        
        if self.nlp is None: self.nlp = spacy.load("en_core_web_sm")
        self.trained = True
        print(f"Model loaded from {load_path}")

    @classmethod
    def from_default_model(cls) -> "PMIModel":
        """Create PMI model with default trained model."""
        default_model_path = Path(__file__).parent / "models" / "pmi-coca_web_ywv-win5-frq5-min2"
        model = cls(name="PMI-COCA_WEB_YWV")
        model.load_model(default_model_path)
        return model

    @staticmethod
    def prep_argparser(parser: "argparse.ArgumentParser") -> None:
        """Add model-specific arguments to the argument parser."""
        parser.add_argument('--model-path', type=str, help='Path to a custom trained PMI model (without extension).')

    @staticmethod
    def from_args(args: "argparse.Namespace") -> "Predictor":
        """Create a model instance from parsed command-line arguments."""
        if args.model_path:
            print(f"Loading custom PMI model from {args.model_path}...")
            model = Predictor()
            model.load_model(Path(args.model_path))
            return model
        else:
            print("Using default PMI model...")
            return Predictor.from_default_model()
