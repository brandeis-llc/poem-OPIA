"""
Stratified sampling + OpenPI join + entity grouping for IAA study.

Produces a JSON file of annotation units, one per entity group per step.
"""

import json
import random
import re
from collections import defaultdict
from pathlib import Path

SILVER_PATH = Path(__file__).parent.parent.parent / (
    "data/silver_standard.jsonl"
)
OUTPUT_PATH = Path(__file__).parent.parent.parent / (
    "data/validation/validation_input.jsonl"
)


def tokenize(sentence):
    """
    Split sentence into tokens with character offsets.
    Separates punctuation from words for clickable UI.
    Returns list of (token_text, start, end) tuples.
    """
    tokens = []
    for m in re.finditer(r"\S+", sentence):
        word = m.group()
        start = m.start()
        # Separate leading punctuation
        while word and not word[0].isalnum():
            tokens.append((word[0], start, start + 1))
            word = word[1:]
            start += 1
        if not word:
            continue
        # Separate trailing punctuation
        trailing = []
        while word and not word[-1].isalnum():
            trailing.append(word[-1])
            word = word[:-1]
        if word:
            tokens.append((word, start, start + len(word)))
        for i, ch in enumerate(reversed(trailing)):
            pos = start + len(word) + len(trailing) - 1 - i
            tokens.append((ch, pos, pos + 1))
    return tokens


def load_silver(path):
    examples = []
    with open(path) as f:
        for line in f:
            examples.append(json.loads(line))
    return examples


def join_transformations(silver_examples, dataset):
    """Join silver examples with OpenPI transformations."""
    joined = []
    for ex in silver_examples:
        doc = dataset.documents[ex["doc_id"]]
        step = doc.steps[ex["step_id"]]
        transformations = [
            {
                "entity": t.entity.text,
                "attribute": t.entity.attribute,
                "before": t.before,
                "after": t.after,
            }
            for t in step.transformations
        ]
        ex["transformations"] = transformations
        joined.append(ex)
    return joined


def group_by_entity(transformations):
    """Group transformations by entity name."""
    groups = defaultdict(list)
    for t in transformations:
        groups[t["entity"]].append({
            "attribute": t["attribute"],
            "before": t["before"],
            "after": t["after"],
        })
    return dict(groups)


def stratified_sample(examples, n=100, seed=42):
    """
    Stratified sample proportional to topic distribution.
    Includes mix of both-model-agreed and single-model.
    """
    random.seed(seed)
    by_topic = defaultdict(list)
    for ex in examples:
        by_topic[ex["topic"]].append(ex)

    sample = []
    for topic, exs in by_topic.items():
        k = max(1, round(len(exs) / len(examples) * n))
        k = min(k, len(exs))
        sample.extend(random.sample(exs, k))

    random.shuffle(sample)
    return sample


def flatten_to_units(sample):
    """
    Flatten sampled steps into annotation units,
    one per entity group per step.
    """
    units = []
    unit_id = 0
    for ex in sample:
        tokens = tokenize(ex["sentence"])
        token_data = [
            {"text": t[0], "start": t[1], "end": t[2]}
            for t in tokens
        ]
        entity_groups = group_by_entity(ex["transformations"])

        # Pre-compute which token indices are silver-selected
        silver = ex["span"]
        silver_token_indices = [
            i for i, t in enumerate(tokens)
            if t[1] >= silver["start"] and t[2] <= silver["end"]
        ]

        for entity, changes in entity_groups.items():
            units.append({
                "unit_id": unit_id,
                "step_key": f"doc{ex['doc_id']}_step{ex['step_id']}",
                "doc_id": ex["doc_id"],
                "step_id": ex["step_id"],
                "topic": ex["topic"],
                "sentence": ex["sentence"],
                "tokens": token_data,
                "silver_span": silver,
                "silver_token_indices": silver_token_indices,
                "entity": entity,
                "changes": changes,
                "source": ex.get("union_metadata", {}).get(
                    "source", "unknown"
                ),
                "match_method": ex.get("match_method", "unknown"),
            })
            unit_id += 1
    return units


def main():
    from utils.data_loaders import OpenPIDatasetV1

    print("Loading silver standard...")
    silver = load_silver(SILVER_PATH)
    print(f"  {len(silver)} examples loaded")

    print("Loading OpenPI dataset...")
    opiv1 = OpenPIDatasetV1()
    dataset = opiv1.read_train()

    print("Joining transformations...")
    joined = join_transformations(silver, dataset)

    print("Stratified sampling...")
    sample = stratified_sample(joined, n=100)
    print(f"  {len(sample)} steps sampled")

    # Topic breakdown
    from collections import Counter
    topics = Counter(ex["topic"] for ex in sample)
    for topic, count in topics.most_common():
        print(f"    {topic}: {count}")

    print("Flattening to annotation units...")
    units = flatten_to_units(sample)
    print(f"  {len(units)} annotation units")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, "w") as f:
        for unit in units:
            f.write(json.dumps(unit) + "\n")
    print(f"Saved to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
