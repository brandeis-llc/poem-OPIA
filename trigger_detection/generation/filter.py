import json
import zipfile
import csv
from collections import defaultdict
from pathlib import Path
from datetime import datetime
from typing import Optional, Dict

import evaluate
import numpy as np
import spacy
import torch
from huggingface_hub import hf_hub_download
from sentence_transformers import SentenceTransformer
from torch.nn.functional import cosine_similarity as cossim
from tqdm import tqdm

from trigger_detection.configs.paths import (
    get_scored_output_path,
    get_silver_data_path,
)
from utils.data_loaders import OpenPIDatasetV1
from utils.models import Document

# Constants from your old scheme.py
EVENT_KEY = "event"
EXAMPLE_KEY = "example"

# Global models and caches to avoid reloading/recomputing
sbert_model = None
spacy_pipeline = None
glove_vectors = None
embedding_cache = {}  # Cache for sentence embeddings
tokenization_cache = {}  # Cache for spacy tokenizations


def load_spacy_model():
    global spacy_pipeline
    if spacy_pipeline is None:
        print("Loading spaCy model...")
        spacy_pipeline = spacy.load("en_core_web_sm")


def load_sbert_model():
    global sbert_model
    if sbert_model is None:
        print("Loading Sentence-BERT model...")
        sbert_model = SentenceTransformer("all-MiniLM-L6-v2")


def load_glove_model(glove_name="glove.6B.50d"):
    global glove_vectors
    if glove_vectors is not None:
        return

    print(f"Loading GloVe vectors: {glove_name}")
    glove_vectors = {}
    zip_name = glove_name.rsplit(".", 1)[0] + ".zip"
    zip_path = Path(hf_hub_download(repo_id="stanfordnlp/glove", filename=zip_name))
    glove_file = zip_path.parent / (glove_name + ".txt")

    if not glove_file.exists():
        with zipfile.ZipFile(zip_path, "r") as zip_ref:
            zip_ref.extractall(zip_path.parent)

    with open(glove_file, "r", encoding="utf8") as f:
        for line in tqdm(f, desc=f"Parsing {glove_file.name}"):
            word, *vector = line.split()
            glove_vectors[word] = torch.tensor([float(v) for v in vector])


def validate_predictions(answer_str: str):
    """
    Validates and parses the LLM's JSON output string.
    """
    answer_str = answer_str.strip()
    
    # Remove code block markers
    if answer_str.startswith("```") and answer_str.endswith("```"):
        answer_str = answer_str[3:-3].strip()
    if answer_str.startswith("json"):
        answer_str = answer_str[4:].strip()
    
    # Handle case where prompt already starts with [ and model continues
    if not answer_str.startswith("["):
        answer_str = "[" + answer_str
    
    # Ensure proper closing bracket if missing
    if not answer_str.endswith("]"):
        # Try to find the last complete JSON object and close properly
        if answer_str.count("{") > answer_str.count("}"):
            # Add missing closing braces
            missing_braces = answer_str.count("{") - answer_str.count("}")
            answer_str += "}" * missing_braces
        if not answer_str.endswith("]"):
            answer_str += "]"
    
    # Clean up common issues
    answer_str = answer_str.replace(",]", "]")  # Remove trailing commas
    
    try:
        return json.loads(answer_str)
    except json.JSONDecodeError as e:
        print(f"JSON parsing error: {e}")
        print(f"Attempted to parse: {repr(answer_str[:200])}...")
        return []


def score_verb(pred_verb: str, gold_sent: str) -> float:
    """
    Scores the predicted verb against the gold sentence using GloVe cosine similarity.
    """
    load_glove_model()
    load_spacy_model()

    pred_tokens = pred_verb.split()
    gold_lemmas = [token.lemma_ for token in spacy_pipeline(gold_sent)]

    scores = []
    for pred_token in pred_tokens:
        if pred_token in glove_vectors and gold_lemmas:
            pred_vector = glove_vectors[pred_token]
            gold_vectors_t = [
                glove_vectors[lemma] for lemma in gold_lemmas if lemma in glove_vectors
            ]
            if gold_vectors_t:
                gold_mat = torch.stack(gold_vectors_t)
                scores.append(
                    torch.max(cossim(pred_vector.unsqueeze(0), gold_mat)).item()
                )

    return sum(scores) / len(scores) if scores else 0.0


def score_example(pred_example: str, gold_sent: str) -> float:
    """
    Scores the predicted example sentence against the gold sentence using Sentence-BERT.
    """
    load_sbert_model()
    
    # Check cache for gold sentence embedding
    if gold_sent not in embedding_cache:
        embedding_cache[gold_sent] = sbert_model.encode([gold_sent])[0]
    
    gold_embedding = embedding_cache[gold_sent]
    pred_embedding = sbert_model.encode([pred_example])[0]
    
    # Calculate cosine similarity
    similarity = np.dot(gold_embedding, pred_embedding) / (
        np.linalg.norm(gold_embedding) * np.linalg.norm(pred_embedding)
    )
    return float(similarity)


def batch_score_examples(examples_list, gold_sentences_list):
    """
    Batch score multiple examples against multiple gold sentences.
    
    Args:
        examples_list: List of predicted example sentences
        gold_sentences_list: List of corresponding gold sentences
    
    Returns:
        List of similarity scores
    """
    load_sbert_model()
    
    # Get unique gold sentences and their embeddings
    unique_gold_sentences = list(set(gold_sentences_list))
    gold_embeddings_needed = [
        sent for sent in unique_gold_sentences if sent not in embedding_cache
    ]
    
    # Batch encode new gold sentences
    if gold_embeddings_needed:
        new_embeddings = sbert_model.encode(gold_embeddings_needed)
        for sent, emb in zip(gold_embeddings_needed, new_embeddings):
            embedding_cache[sent] = emb
    
    # Batch encode all predicted examples
    pred_embeddings = sbert_model.encode(examples_list)
    
    # Calculate similarities
    scores = []
    for i, (pred_emb, gold_sent) in enumerate(
        zip(pred_embeddings, gold_sentences_list)
    ):
        gold_emb = embedding_cache[gold_sent]
        
        # Cosine similarity
        similarity = np.dot(pred_emb, gold_emb) / (
            np.linalg.norm(pred_emb) * np.linalg.norm(gold_emb)
        )
        scores.append(float(similarity))
    
    return scores


def find_trigger_span(sentence: str, predicted_trigger: str, 
                     similarity_threshold: float = 0.7) -> Optional[Dict]:
    """
    Find the span of predicted_trigger in sentence using multiple strategies.
    
    Returns:
        Dict with 'start', 'end', 'text', 'method', 'confidence' or None if not found
    """
    load_spacy_model()
    load_sbert_model()
    
    # Check tokenization cache
    if sentence not in tokenization_cache:
        doc = spacy_pipeline(sentence)
        tokenization_cache[sentence] = [
            (token.text, token.idx, token.idx + len(token.text), token.lemma_)
            for token in doc
        ]
    
    tokens = tokenization_cache[sentence]
    
    # Strategy 1: Exact string matching
    span = _exact_match(sentence, predicted_trigger)
    if span:
        return {**span, "method": "exact", "confidence": 1.0}
    
    # Strategy 2: Lemmatized matching  
    span = _lemma_match(tokens, predicted_trigger)
    if span:
        return {**span, "method": "lemma", "confidence": 0.9}
    
    # Strategy 3: Semantic similarity matching
    span = _semantic_match(tokens, predicted_trigger, similarity_threshold)
    if span:
        return span
        
    # Strategy 4: Partial word matching
    span = _partial_match(tokens, predicted_trigger)
    if span:
        return {**span, "method": "partial", "confidence": 0.6}
    
    return None


def _exact_match(sentence: str, trigger: str) -> Optional[Dict]:
    """Find exact string matches (case-insensitive)."""
    trigger_lower = trigger.lower()
    sentence_lower = sentence.lower()
    
    # Handle multi-word triggers
    for phrase in [trigger, trigger.split()[0] if " " in trigger else trigger]:
        phrase_lower = phrase.lower()
        start = sentence_lower.find(phrase_lower)
        if start != -1:
            # Find word boundaries
            if (start == 0 or not sentence[start - 1].isalnum()) and (
                start + len(phrase) == len(sentence) or 
                not sentence[start + len(phrase)].isalnum()
            ):
                return {
                    "start": start,
                    "end": start + len(phrase),
                    "text": sentence[start : start + len(phrase)],
                }
    return None


def _lemma_match(tokens, trigger: str) -> Optional[Dict]:
    """Find matches using lemmatized forms."""
    trigger_lemma = spacy_pipeline(trigger)[0].lemma_.lower()
    
    for text, start, end, lemma in tokens:
        if lemma.lower() == trigger_lemma and text.isalpha():
            return {"start": start, "end": end, "text": text}
    return None


def _semantic_match(tokens, trigger: str, 
                   similarity_threshold: float) -> Optional[Dict]:
    """Find semantically similar tokens using sentence embeddings."""
    trigger_embedding = sbert_model.encode([trigger])
    
    best_match = None
    best_score = 0
    
    for text, start, end, lemma in tokens:
        if text.isalpha() and len(text) > 2:  # Skip short words and punctuation
            token_embedding = sbert_model.encode([text])
            similarity = sbert_model.similarity(
                trigger_embedding, token_embedding
            )[0][0].item()
            
            if similarity > similarity_threshold and similarity > best_score:
                best_score = similarity
                best_match = {
                    "start": start,
                    "end": end, 
                    "text": text,
                    "method": "semantic",
                    "confidence": similarity,
                }
    
    return best_match


def _partial_match(tokens, trigger: str) -> Optional[Dict]:
    """Find partial string matches within words."""
    trigger_lower = trigger.lower()
    
    for text, start, end, lemma in tokens:
        text_lower = text.lower()
        if (len(trigger_lower) >= 3 and trigger_lower in text_lower and 
            text.isalpha()):
            return {"start": start, "end": end, "text": text}
    return None


def generate_quality_report(
    silver_examples: list,
    steps_per_topic: Dict[str, int],
    successful_generations_per_topic: Dict[str, int],
    all_generated_per_topic: Dict[str, int],
) -> dict:
    """
    Analyzes the final silver standard data to generate a quality report,
    grouped by topic.
    """
    data_by_topic = defaultdict(list)
    for ex in silver_examples:
        data_by_topic[ex["topic"]].append(ex)
        data_by_topic["all"].append(ex)

    nested_results = {}
    all_topics = (
        set(steps_per_topic.keys())
        | set(successful_generations_per_topic.keys())
        | set(all_generated_per_topic.keys())
        | set(data_by_topic.keys())
    )
    if not all_topics:
        return {
            "all": {
                "total_silver_examples": 0,
                "quality_assessment": "No data to report.",
            }
        }

    for topic in all_topics:
        examples = data_by_topic.get(topic, [])
        total_examples = len(examples)

        if total_examples > 0:
            avg_verb_score = (
                sum(ex["scores"]["verb_score"] for ex in examples) / total_examples
            )
            avg_example_score = (
                sum(ex["scores"]["example_score"] for ex in examples) / total_examples
            )
            avg_combined_score = (
                sum(ex["scores"]["combined_score"] for ex in examples) / total_examples
            )
            avg_span_confidence = (
                sum(ex["confidence"] for ex in examples) / total_examples
            )

            method_counts = {}
            for ex in examples:
                method = ex["match_method"]
                method_counts[method] = method_counts.get(method, 0) + 1
            method_distribution = {k: v / total_examples for k, v in method_counts.items()}
        else:
            avg_verb_score = 0.0
            avg_example_score = 0.0
            avg_combined_score = 0.0
            avg_span_confidence = 0.0
            method_distribution = {}

        nested_results[topic] = {
            "total_steps_in_source": steps_per_topic.get(topic, 0),
            "total_generated_attempts": all_generated_per_topic.get(topic, 0),
            "num_successful_generations": successful_generations_per_topic.get(
                topic, 0
            ),
            "total_silver_examples": total_examples,
            "average_verb_score": avg_verb_score,
            "average_example_score": avg_example_score,
            "average_combined_score": avg_combined_score,
            "average_span_confidence": avg_span_confidence,
            "span_method_distribution": method_distribution,
        }

    return nested_results


def filter_score_and_convert_to_spans(
    input_file: Path, model_name: str, run_id: str, score_threshold: float
):
    """
    Processes consolidated generation JSON, scores all triggers, finds spans,
    and creates dual outputs: detailed scoring CSV and final silver JSONL.

    Args:
        input_file: Path to the consolidated JSON file from generation
        model_name: Model name for output paths
        run_id: Run ID for output paths  
        score_threshold: Minimum combined score for silver data inclusion
    """
    print(f"Starting integrated filtering and span conversion...")
    print(f"Input file: {input_file}")
    print(f"Score threshold: {score_threshold}")

    # Load dataset metadata for topic lookup
    print("Loading OpenPI V1 training split for metadata...")
    try:
        v1_loader = OpenPIDatasetV1()
        train_ds = v1_loader.read_train()
        documents = train_ds.documents
        print(f"Loaded metadata for {len(documents)} documents.")
    except FileNotFoundError as e:
        print(f"Warning: Could not load OpenPI V1 data for topic lookup: {e}")
        documents = {}

    steps_per_topic = defaultdict(int)
    for doc in documents.values():
        num_steps = len(doc.steps)
        steps_per_topic[doc.topic] += num_steps
        steps_per_topic["all"] += num_steps

    # Get output paths
    scored_output_path = get_scored_output_path(model_name, run_id, score_threshold)
    silver_output_path = get_silver_data_path(model_name, run_id, score_threshold)

    print(f"Scored output: {scored_output_path}")
    print(f"Silver output: {silver_output_path}")

    # Load the consolidated generation data
    with open(input_file, "r") as f:
        generation_data = json.load(f)

    generated_examples = generation_data.get("generated", {})
    if not generated_examples:
        print("No generated examples found in input file")
        return

    successful_generations_per_topic = defaultdict(int)
    for ex_data in generated_examples.values():
        if "generations" in ex_data:
            doc_id = ex_data.get("doc_num")
            doc = documents.get(doc_id)
            topic = doc.topic if doc else "unknown"
            successful_generations_per_topic[topic] += 1
            successful_generations_per_topic["all"] += 1

    # Track error items to adjust successful generation counts
    error_items_per_topic = defaultdict(int)

    # Track all generated items (regardless of success/error)
    all_generated_per_topic = defaultdict(int)

    print(f"Found {len(generated_examples)} generated examples to process")

    # Prepare output data
    all_scores = []  # For detailed CSV
    silver_examples = []  # For final JSONL

    # Collect all data for batch processing
    print("Collecting predictions for batch processing...")
    batch_data = []

    for original_id, example_data in generated_examples.items():
        # Count all generated items (regardless of success)
        doc_id = example_data.get("doc_num")
        doc = documents.get(doc_id)
        topic = doc.topic if doc else "unknown"
        all_generated_per_topic[topic] += 1
        all_generated_per_topic["all"] += 1

        # Skip examples that failed during generation and have no predictions
        if "error" in example_data and not example_data.get("generations"):
            # Track this error for report adjustment
            error_items_per_topic[topic] += 1
            error_items_per_topic["all"] += 1
            continue

        # Get data from the consolidated format
        doc_id = example_data["doc_num"]
        step_id = example_data["step_num"]
        gold_sentence = example_data["gold_sentence"]
        predictions = example_data.get("generations", [])

        if not predictions:
            continue

        for pred in predictions:
            # Check for malformed prediction items (e.g., strings in a list of dicts)
            if (
                not isinstance(pred, dict)
                or EVENT_KEY not in pred
                or EXAMPLE_KEY not in pred
            ):
                # Add a failure record directly to the results for the CSV output
                all_scores.append(
                    {
                        "doc_id": doc_id,
                        "step_id": step_id,
                        "gold_sentence": gold_sentence,
                        "predicted_trigger": f"MALFORMED: {str(pred)[:50]}",
                        "predicted_example": "",
                        "verb_score": 0.0,
                        "example_score": 0.0,
                        "combined_score": 0.0,
                        "span_found": False,
                        "span_confidence": 0.0,
                        "span_method": "none",
                        "selected": False,
                        "span_info": None,
                    }
                )
                continue  # Skip this malformed item and move to the next

            # If valid, add to the batch for scoring
            batch_data.append(
                {
                    "doc_id": doc_id,
                    "step_id": step_id,
                    "gold_sentence": gold_sentence,
                    "trigger": pred[EVENT_KEY],
                    "example": pred[EXAMPLE_KEY],
                    "original_id": original_id,
                }
            )

    print(f"Batch processing {len(batch_data)} predictions...")

    # Batch score all examples
    examples_list = [item["example"] for item in batch_data]
    gold_sentences_list = [item["gold_sentence"] for item in batch_data]

    print("Batch scoring examples with Sentence-BERT...")
    example_scores = batch_score_examples(examples_list, gold_sentences_list)

    # Process predictions with batch scores
    print("Processing individual predictions...")
    example_groups = {}  # Group by original_id for selection

    for i, (item, example_score) in enumerate(
        tqdm(
            zip(batch_data, example_scores),
            total=len(batch_data),
            desc="Processing predictions",
        )
    ):
        # Calculate verb score (still individual due to GloVe complexity)
        verb_score = score_verb(item["trigger"], item["gold_sentence"])
        combined_score = verb_score * example_score

        # Find span with early exit for performance
        span_info = find_trigger_span(item["gold_sentence"], item["trigger"])
        span_found = span_info is not None
        span_confidence = span_info["confidence"] if span_info else 0.0
        span_method = span_info["method"] if span_info else "none"

        scored_pred = {
            "doc_id": item["doc_id"],
            "step_id": item["step_id"],
            "gold_sentence": item["gold_sentence"],
            "predicted_trigger": item["trigger"],
            "predicted_example": item["example"],
            "verb_score": verb_score,
            "example_score": example_score,
            "combined_score": combined_score,
            "span_found": span_found,
            "span_confidence": span_confidence,
            "span_method": span_method,
            "span_info": span_info,
            "selected": False,
        }

        # Group by original example
        original_id = item["original_id"]
        if original_id not in example_groups:
            example_groups[original_id] = []
        example_groups[original_id].append(scored_pred)

    # Select best predictions and create outputs
    print("Selecting best predictions...")
    for original_id, scored_predictions in example_groups.items():
        # Select best prediction with valid span
        valid_predictions = [p for p in scored_predictions if p["span_found"]]

        if valid_predictions:
            # Choose best from valid predictions
            best_pred = max(
                valid_predictions,
                key=lambda x: x["combined_score"] * x["span_confidence"],
            )
            best_pred["selected"] = True

            # Add to silver data if meets threshold
            if best_pred["combined_score"] >= score_threshold:
                # Enrich with topic information
                doc = documents.get(best_pred["doc_id"])
                topic = doc.topic if doc else "unknown"
                topic_id = doc.topic_id if doc else Document.TOPIC_TO_ID["unknown"]

                silver_example = {
                    "doc_id": best_pred["doc_id"],
                    "step_id": best_pred["step_id"],
                    "topic": topic,
                    "topic_id": topic_id,
                    "sentence": best_pred["gold_sentence"],
                    "predicted_trigger": best_pred["predicted_trigger"],
                    "predicted_example": best_pred["predicted_example"],
                    "span": {
                        "start": best_pred["span_info"]["start"],
                        "end": best_pred["span_info"]["end"],
                        "text": best_pred["span_info"]["text"],
                    },
                    "match_method": best_pred["span_method"],
                    "confidence": best_pred["span_confidence"],
                    "scores": {
                        "verb_score": best_pred["verb_score"],
                        "example_score": best_pred["example_score"],
                        "combined_score": best_pred["combined_score"],
                    },
                    "timestamp": datetime.now().isoformat(),
                }
                silver_examples.append(silver_example)

        # Add all scored predictions to detailed output
        all_scores.extend(scored_predictions)

    # Write detailed scoring CSV
    with open(scored_output_path, "w") as f:
        f.write(
            "doc_id,step_id,gold_sentence,predicted_trigger,predicted_example,"
            "verb_score,example_score,combined_score,span_found,"
            "span_confidence,span_method,selected\n"
        )

        for score_data in all_scores:
            f.write(
                f'{score_data["doc_id"]},{score_data["step_id"]},'
                f'"{score_data["gold_sentence"].replace(chr(34), "")}",'
                f'"{score_data["predicted_trigger"]}",'
                f'"{score_data["predicted_example"]}",'
                f'{score_data["verb_score"]:.4f},'
                f'{score_data["example_score"]:.4f},'
                f'{score_data["combined_score"]:.4f},'
                f'{score_data["span_found"]},'
                f'{score_data["span_confidence"]:.4f},'
                f'{score_data["span_method"]},'
                f'{score_data["selected"]}\n'
            )

    # Write final silver JSONL
    with open(silver_output_path, "w") as f:
        for example in silver_examples:
            f.write(json.dumps(example) + "\n")

    print(f"\n=== Processing Complete ===")
    print(f"Total predictions scored: {len(all_scores)}")
    print(
        f"Predictions with valid spans: {len([s for s in all_scores if s['span_found']])}"
    )
    print(f"Examples selected for silver data: {len(silver_examples)}")
    print(f"Detailed scores saved to: {scored_output_path}")
    print(f"Silver data saved to: {silver_output_path}")

    # Adjust successful_generations to exclude error items
    total_errors = sum(error_items_per_topic.values())
    print(f"\nAdjusting successful generation counts (removing "
          f"{total_errors} error items)...")
    adjusted_successful_generations_per_topic = defaultdict(int)
    for topic in successful_generations_per_topic.keys():
        adjusted_successful_generations_per_topic[topic] = (
            successful_generations_per_topic[topic] -
            error_items_per_topic[topic]
        )

    # Show corrections per topic
    for topic in sorted(error_items_per_topic.keys()):
        if error_items_per_topic[topic] > 0:
            print(f"  {topic}: removed {error_items_per_topic[topic]} "
                  f"errors from successful count")

    # Generate and save the quality report
    print("\nGenerating quality report...")
    quality_report = generate_quality_report(
        silver_examples, steps_per_topic,
        adjusted_successful_generations_per_topic,
        all_generated_per_topic
    )
    report_path = scored_output_path.with_suffix(".quality.csv")

    # Get all possible span methods for header
    all_span_methods = set()
    for topic_metrics in quality_report.values():
        if "span_method_distribution" in topic_metrics:
            all_span_methods.update(topic_metrics["span_method_distribution"].keys())

    fieldnames = [
        "topic",
        "total_steps_in_source",
        "total_generated_attempts",
        "num_successful_generations",
        "total_silver_examples",
        "average_verb_score",
        "average_example_score",
        "average_combined_score",
        "average_span_confidence",
    ] + [f"span_method_{method}_dist" for method in sorted(list(all_span_methods))]

    with open(report_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()

        topic_order = ["all"] + sorted([k for k in quality_report.keys() if k != "all"])

        for topic in topic_order:
            if topic not in quality_report:
                continue

            metrics = quality_report[topic]
            if "quality_assessment" in metrics:
                writer.writerow(
                    {
                        "topic": topic,
                        "total_silver_examples": metrics.get("total_silver_examples", 0),
                        "average_verb_score": metrics.get("quality_assessment", ""),
                    }
                )
                continue

            row = {"topic": topic}

            # Add standard metrics
            for key, value in metrics.items():
                if key != "span_method_distribution":
                    row[key] = value

            # Add distribution metrics
            dist_metrics = metrics.get("span_method_distribution", {})
            for method, value in dist_metrics.items():
                row[f"span_method_{method}_dist"] = value

            writer.writerow(row)

    print(f"Quality report saved to: {report_path}")

    return scored_output_path, silver_output_path, report_path
