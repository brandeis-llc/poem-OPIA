# Prediction Pipeline Performance Summary

| Pipeline | All F1 | All Prec | All Rec | All IoU | Cars F1 | Cars IoU | Food F1 | Food IoU | Hobbies F1 | Hobbies IoU | Home F1 | Home IoU | Sports F1 | Sports IoU |
|----------|--------|----------|---------|---------|---------|----------|---------|----------|------------|-------------|---------|----------|-----------|------------|
| PointwiseMutualInformation | *0.144* | *0.144* | *0.144* | *0.146* | 0.250 | 0.250 | 0.116 | 0.116 | 0.176 | 0.177 | 0.167 | 0.167 | 0.191 | 0.201 |
| EVITA | 0.657 | 0.548 | **0.822** | **0.835** | **0.638** | **0.880** | 0.659 | **0.827** | 0.642 | **0.817** | **0.708** | **0.859** | 0.589 | **0.806** |
| VNP | 0.621 | 0.522 | 0.767 | 0.790 | 0.571 | 0.783 | 0.607 | 0.774 | 0.619 | 0.775 | 0.667 | 0.820 | 0.595 | 0.793 |
| BERTlike-roberta-base | **0.659** | 0.586 | 0.752 | 0.780 | 0.623 | 0.826 | **0.667** | 0.819 | **0.659** | 0.762 | 0.676 | 0.760 | **0.625** | 0.735 |
| LLM-gemma-2b | *0.015* | *0.023* | *0.011* | *0.043* | *0.000* | *0.045* | *0.029* | *0.058* | *0.000* | *0.036* | *0.014* | *0.036* | *0.000* | *0.024* |
| LLM-gemma-3-12b | 0.516 | 0.440 | 0.624 | 0.728 | 0.583 | 0.798 | 0.491 | 0.706 | 0.497 | 0.691 | 0.642 | 0.814 | 0.397 | 0.632 |
| LLM-gemma-3n-4b | 0.413 | 0.367 | 0.472 | 0.662 | 0.455 | 0.725 | 0.358 | 0.617 | 0.447 | 0.685 | 0.473 | 0.731 | 0.371 | 0.520 |
| LLM-gemma-7b | 0.421 | 0.350 | 0.528 | 0.667 | 0.500 | 0.793 | 0.383 | 0.640 | 0.387 | 0.630 | 0.522 | 0.772 | 0.336 | 0.511 |
| LLM-gpt-3.5-turbo | 0.247 | 0.218 | 0.286 | 0.658 | 0.281 | 0.724 | 0.233 | 0.602 | 0.239 | 0.623 | 0.286 | 0.731 | 0.225 | 0.549 |
| LLM-gpt-5 | 0.569 | **0.690** | 0.483 | 0.506 | 0.618 | 0.529 | 0.601 | 0.558 | 0.564 | 0.523 | 0.548 | 0.470 | 0.500 | 0.402 |
| LLM-gpt-5-mini | 0.622 | 0.623 | 0.621 | 0.659 | 0.629 | 0.720 | 0.639 | 0.693 | 0.615 | 0.622 | 0.641 | 0.687 | 0.531 | 0.543 |
| LLM-gpt-oss-20b | 0.517 | 0.585 | 0.464 | 0.501 | 0.400 | 0.378 | 0.542 | 0.533 | 0.527 | 0.486 | 0.533 | 0.514 | 0.500 | 0.459 |
| LLM-qwen2.5-14b | 0.466 | 0.413 | 0.536 | 0.682 | 0.578 | 0.734 | 0.399 | 0.631 | 0.478 | 0.675 | 0.553 | 0.768 | 0.412 | 0.580 |
| LLM-qwen3-14b | 0.524 | 0.463 | 0.604 | 0.711 | 0.622 | 0.748 | 0.492 | 0.706 | 0.494 | 0.621 | 0.628 | 0.783 | 0.451 | 0.629 |

**Notes:**
- **Bold**: Highest score in each column
- *Italic*: Lowest score in each column
- For pipelines with multiple datasets, the row with the highest "All" F1 score was selected
- Topic abbreviations: Cars = Cars & Other Vehicles, Food = Food and Entertaining, Hobbies = Hobbies and Crafts, Home = Home and Garden, Sports = Sports and Fitness

## Evaluation Metrics Explained

### Exact Match (EM) Metrics
**Exact Match F1, Precision, and Recall** require the predicted trigger span to **exactly match** the gold standard annotation:
- A prediction is only counted as correct if both the start and end positions are identical to the reference
- This is a **strict** evaluation metric that penalizes any boundary errors
- Useful for applications requiring precise trigger identification (e.g., structured event extraction)

### Intersection over Union (IoU)
**Average IoU** measures the **overlap** between predicted and gold spans:
- IoU = |Predicted ∩ Gold| / |Predicted ∪ Gold|
- Ranges from 0 (no overlap) to 1 (perfect match)
- This is a **lenient** metric that gives partial credit for overlapping spans
- Useful for understanding whether the model identifies approximately correct trigger locations

### Key Differences and Observations

1. **IoU consistently higher than EM F1**: Across all pipelines, IoU scores exceed EM F1 scores, indicating that models often identify the correct trigger region but struggle with exact boundary detection.

2. **Gap size varies by pipeline**:
   - **EVITA**: Large gap (All: F1=0.657, IoU=0.835, Δ=0.178) — finds correct regions but imprecise boundaries
   - **BERTlike-roberta-base**: Moderate gap (All: F1=0.659, IoU=0.780, Δ=0.121) — better boundary precision
   - **LLM-gpt-5**: Small gap (All: F1=0.569, IoU=0.506, Δ=-0.063) — **negative gap** suggests precision issues (predicting non-overlapping or poorly overlapping spans)

3. **Recall vs. Precision trade-off**:
   - **EVITA** achieves highest recall (0.822) but lower precision (0.548) — generates more candidates with approximate boundaries
   - **LLM-gpt-5** shows highest precision (0.690) but lower recall (0.483) — conservative predictions

4. **Practical implications**:
   - For downstream tasks requiring exact triggers (e.g., template filling), **EM F1** is the critical metric → **BERTlike-roberta-base** performs best
   - For tasks needing trigger detection with post-processing (e.g., human review), **IoU** may be more relevant → **EVITA** excels
   - The **EM-IoU gap** indicates potential for improvement through better boundary detection mechanisms
