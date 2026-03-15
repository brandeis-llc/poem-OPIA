# Human Validation Study

Verification of the OPIA silver standard event trigger annotations.
Two annotators independently verified a stratified sample of 452 annotation units (101 steps).

## Task Design

This is a **verification** task, not a full re-annotation.
Given existing state-change tuples from OpenPI and a silver trigger span from the OPIA pipeline, annotators make one of three decisions per unit:

- confirm the pre-highlighted trigger (F)
- select a different trigger span, then confirm (click + F)
- trash the unit as unannotatable (X)

Each unit presents one entity group within a step: all attribute changes for a single entity, the full sentence with clickable tokens, and the silver trigger pre-highlighted.
See [GUIDELINES.md](GUIDELINES.md) for annotator-facing instructions.

### Why Per-Entity Grouping

- per-step: confusing when a step contains multiple events (e.g., "Slice onion and put in the pan")
- per-transformation: too many units (~4,600); many redundant (same entity, multiple attributes)
- per-entity: ~450 units for 100 steps; eliminates redundancy while cleanly separating multi-event steps

### Sampling

101 steps stratified by topic, proportional to the full dataset distribution:

| Topic | Steps | Units |
|---|---|---|
| Food and Entertaining | ~32 | 146 |
| Home and Garden | ~27 | 118 |
| Hobbies and Crafts | ~23 | 103 |
| Sports and Fitness | ~12 | 53 |
| Cars & Other Vehicles | ~7 | 32 |

Source distribution: both models agreed (155 units), file1 only (179), file2 only (118).

## Package Structure

```
trigger_detection/validation/
├── sample.py          # stratified sampling + OpenPI join + entity grouping
├── app.py             # Flask annotation server
├── compute_iaa.py     # Cohen's kappa + agreement stats
├── GUIDELINES.md      # annotator-facing instructions
└── templates/
    └── index.html     # single-page annotation UI
```

Data lives at the repo root under `data/validation/`:

```
data/validation/
├── validation_input.jsonl   # 452 precomputed annotation units
├── annotator_A.json
└── annotator_B.json
```

### Running

```bash
# Generate sample (one-time)
python -m trigger_detection.validation.sample

# Start annotation server
python -m trigger_detection.validation.app --annotator A --port 5000

# Compute IAA
python -m trigger_detection.validation.compute_iaa
```

---

## Results

### Per-Annotator Summary

| Metric | A | B |
|---|---|---|
| Confirmed | 446 (98.7%) | 440 (97.3%) |
| Trashed | 6 (1.3%) | 12 (2.7%) |
| Silver accepted as-is | 337/446 (75.6%) | 336/440 (76.4%) |
| Trigger corrected | 109/446 (24.4%) | 104/440 (23.6%) |
| Active annotation time | 23.3 min | 19.9 min |
| Median time per unit | 1.6 s | 1.3 s |

### Inter-Annotator Agreement

| Metric | Value |
|---|---|
| Action agreement (confirm/trash) | 444/452 (98.2%) |
| Action kappa | 0.548 |
| Exact span match (both confirmed) | 406/439 (92.5%) |
| Relaxed span match (any overlap) | 410/439 (93.4%) |
| Decision kappa (accept vs correct) | 0.857 |

Action kappa is moderate (0.548) due to the extreme class skew (>97% confirm); raw agreement is 98.2%.
Decision kappa (0.857) measures whether annotators agree on *accept silver* vs *correct it* — near-perfect agreement.

### Decision Breakdown (both confirmed, n=439)

| Category | Count |
|---|---|
| Both accepted silver | 322 (73.3%) |
| Both corrected, same span | 84 (19.1%) |
| A accepted, B corrected | 10 (2.3%) |
| A corrected, B accepted | 13 (3.0%) |
| Both corrected, different span | 6 (1.4%) |

27 total span disagreements; 6 are genuine (both corrected to different spans), the rest stem from one annotator accepting silver while the other corrected.

### Trashed Units

5 units trashed by both annotators — all from a single negation sentence ("Resist the temptation to use the hoop...").
1 trashed by A only; 7 trashed by B only (negation sentences, nonsensical entities).

### Error Categories from Annotation

Recurring patterns observed across disagreements and corrections:

- coordinated predicates: "Cut and push", "Search and click" — two events in one sentence, annotators pick different verbs depending on the entity
- light verb constructions: "bring to a boil", "place on medium heat", "take a step" — syntactic head ≠ semantic trigger
- phrasal verbs: "turn on", "hold down" — silver picks the head verb only, missing the particle
- negation/advice sentences: "Resist the temptation to...", "Do not pull..." — no actual event occurs
- exhaustive body-part annotations in sports: "lie down" triggers annotations on body, back, head, arm — OpenPI artifact
- multi-event conflation: "cut apple and place there" produces both shape and location changes for the same entity, but from different clauses

### Per-Topic Breakdown

| Topic | N | Acc% A | Acc% B | Trash A | Trash B | Exact% | Relax% |
|---|---|---|---|---|---|---|---|
| Food and Entertaining | 146 | 79.5 | 77.4 | 0 | 0 | 97.9 | 97.9 |
| Home and Garden | 118 | 77.1 | 74.1 | 0 | 2 | 86.2 | 86.2 |
| Hobbies and Crafts | 103 | 67.6 | 75.5 | 1 | 1 | 89.1 | 90.1 |
| Sports and Fitness | 53 | 87.5 | 86.4 | 5 | 9 | 100.0 | 100.0 |
| Cars & Other Vehicles | 32 | 59.4 | 68.8 | 0 | 0 | 90.6 | 100.0 |

Food has the highest exact agreement (97.9%); Cars has the lowest silver acceptance (59-69%) but high inter-annotator agreement when correcting (100% relaxed).
Sports has high acceptance but the most trash — driven by negation sentences and exhaustive body-part annotations.
