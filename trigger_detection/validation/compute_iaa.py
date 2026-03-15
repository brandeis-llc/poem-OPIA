"""
Compute inter-annotator agreement for the human validation study.

Reads two annotator files and the sample data, computes:
- Silver acceptance rate per annotator
- Trash rate per annotator
- Correction rate per annotator
- Inter-annotator agreement (exact match and relaxed kappa)
- Per-topic breakdown
- Disagreement report
"""

import json
import argparse
from collections import defaultdict
from pathlib import Path


_BASE = Path(__file__).parent.parent.parent
ANNOTATIONS_DIR = _BASE / "data" / "validation"
SAMPLE_PATH = _BASE / "data" / "validation" / "validation_input.jsonl"


def load_annotator(path):
    with open(path) as f:
        data = json.load(f)
    return data["annotations"]


def load_sample(path):
    with open(path) as f:
        units = [json.loads(line) for line in f if line.strip()]
    return {str(u["unit_id"]): u for u in units}


def span_tuple(ann):
    """Extract (start, end) from annotation, or None if trashed."""
    if ann["action"] == "trash":
        return None
    sp = ann.get("selected_span")
    if sp is None:
        return None
    return (sp["start"], sp["end"])


def spans_overlap(s1, s2):
    """Check if two (start, end) spans have any character overlap."""
    return s1[0] < s2[1] and s2[0] < s1[1]


def cohens_kappa(agreements, total):
    """
    Compute Cohen's kappa from raw counts.

    For nominal categories, we compute expected agreement
    from marginal distributions of both annotators.
    """
    if total == 0:
        return float("nan")
    po = agreements / total
    pe = 0.5  # chance agreement for binary match
    if pe == 1.0:
        return float("nan")
    return (po - pe) / (1.0 - pe)


def cohens_kappa_categorical(labels_a, labels_b, categories):
    """
    Compute Cohen's kappa for categorical labels using
    marginal-based expected agreement.
    """
    n = len(labels_a)
    if n == 0:
        return float("nan")

    # Observed agreement
    agree = sum(1 for a, b in zip(labels_a, labels_b) if a == b)
    po = agree / n

    # Expected agreement from marginals
    pe = 0.0
    for cat in categories:
        fa = sum(1 for a in labels_a if a == cat) / n
        fb = sum(1 for b in labels_b if b == cat) / n
        pe += fa * fb

    if pe >= 1.0:
        return float("nan")
    return (po - pe) / (1.0 - pe)


def per_annotator_stats(anns, sample, label):
    """Print per-annotator summary statistics."""
    total = len(anns)
    confirm = sum(
        1 for a in anns.values() if a["action"] == "confirm"
    )
    trash = total - confirm
    changed = sum(
        1 for a in anns.values()
        if a["action"] == "confirm" and a.get("changed", False)
    )
    accepted = confirm - changed

    # Active time (exclude >60s idle)
    active = [
        a["time_ms"] for a in anns.values()
        if a.get("time_ms", 0) <= 60000
    ]
    active_min = sum(active) / 60000 if active else 0
    median_s = sorted(active)[len(active) // 2] / 1000 if active else 0

    print(f"\n  Annotator {label}:")
    print(f"    Units:     {total}")
    print(f"    Confirmed: {confirm} ({100*confirm/total:.1f}%)")
    print(f"    Trashed:   {trash} ({100*trash/total:.1f}%)")
    print(f"    Accepted silver: {accepted}/{confirm}"
          f" ({100*accepted/confirm:.1f}%)")
    print(f"    Corrected: {changed}/{confirm}"
          f" ({100*changed/confirm:.1f}%)")
    print(f"    Active time: {active_min:.1f} min"
          f" (median {median_s:.1f} s/unit)")
    return {
        "total": total, "confirm": confirm, "trash": trash,
        "changed": changed, "accepted": accepted,
    }


def compute_agreement(anns_a, anns_b, sample):
    """Compute IAA metrics between two annotators."""
    unit_ids = sorted(
        set(anns_a.keys()) & set(anns_b.keys()),
        key=lambda x: int(x)
    )

    # Action agreement (confirm vs trash)
    action_labels_a = [anns_a[uid]["action"] for uid in unit_ids]
    action_labels_b = [anns_b[uid]["action"] for uid in unit_ids]
    action_agree = sum(
        1 for a, b in zip(action_labels_a, action_labels_b) if a == b
    )
    action_kappa = cohens_kappa_categorical(
        action_labels_a, action_labels_b,
        ["confirm", "trash"]
    )

    # Span agreement (only units where both confirmed)
    both_confirmed = [
        uid for uid in unit_ids
        if anns_a[uid]["action"] == "confirm"
        and anns_b[uid]["action"] == "confirm"
    ]

    exact_match = 0
    relaxed_match = 0
    disagreements = []

    for uid in both_confirmed:
        sa = span_tuple(anns_a[uid])
        sb = span_tuple(anns_b[uid])
        if sa is None or sb is None:
            continue
        if sa == sb:
            exact_match += 1
            relaxed_match += 1
        elif spans_overlap(sa, sb):
            relaxed_match += 1
            disagreements.append((uid, "partial", sa, sb))
        else:
            disagreements.append((uid, "full", sa, sb))

    n_conf = len(both_confirmed)

    # For span kappa: categorize each annotator's decision as
    # "accept_silver" or "correct" and compute kappa on that
    decision_a = []
    decision_b = []
    for uid in both_confirmed:
        ca = anns_a[uid].get("changed", False)
        cb = anns_b[uid].get("changed", False)
        decision_a.append("correct" if ca else "accept")
        decision_b.append("correct" if cb else "accept")

    decision_kappa = cohens_kappa_categorical(
        decision_a, decision_b, ["accept", "correct"]
    )

    print("\n--- Inter-Annotator Agreement ---")
    print(f"\n  Action agreement (confirm/trash):")
    print(f"    Agreed: {action_agree}/{len(unit_ids)}"
          f" ({100*action_agree/len(unit_ids):.1f}%)")
    print(f"    Kappa:  {action_kappa:.3f}")

    print(f"\n  Span agreement (both confirmed, n={n_conf}):")
    print(f"    Exact match: {exact_match}/{n_conf}"
          f" ({100*exact_match/n_conf:.1f}%)")
    print(f"    Relaxed (overlap): {relaxed_match}/{n_conf}"
          f" ({100*relaxed_match/n_conf:.1f}%)")

    print(f"\n  Decision agreement (accept vs correct silver):")
    print(f"    Kappa:  {decision_kappa:.3f}")

    return {
        "unit_ids": unit_ids,
        "both_confirmed": both_confirmed,
        "exact_match": exact_match,
        "relaxed_match": relaxed_match,
        "disagreements": disagreements,
        "action_kappa": action_kappa,
        "decision_kappa": decision_kappa,
    }


def per_topic_breakdown(anns_a, anns_b, sample, agreement):
    """Print per-topic breakdown of agreement metrics."""
    unit_ids = agreement["unit_ids"]
    by_topic = defaultdict(list)
    for uid in unit_ids:
        topic = sample[uid]["topic"]
        by_topic[topic].append(uid)

    print("\n--- Per-Topic Breakdown ---")
    header = (
        f"  {'Topic':<25} {'N':>4} "
        f"{'AccA%':>6} {'AccB%':>6} "
        f"{'TrA':>4} {'TrB':>4} "
        f"{'Exact%':>7} {'Relax%':>7}"
    )
    print(header)

    for topic in sorted(by_topic, key=lambda t: len(by_topic[t]),
                        reverse=True):
        uids = by_topic[topic]
        n = len(uids)

        # Per-annotator acceptance
        conf_a = [
            uid for uid in uids
            if anns_a[uid]["action"] == "confirm"
        ]
        conf_b = [
            uid for uid in uids
            if anns_b[uid]["action"] == "confirm"
        ]
        trash_a = n - len(conf_a)
        trash_b = n - len(conf_b)
        acc_a = sum(
            1 for uid in conf_a
            if not anns_a[uid].get("changed", False)
        )
        acc_b = sum(
            1 for uid in conf_b
            if not anns_b[uid].get("changed", False)
        )
        acc_a_pct = 100 * acc_a / len(conf_a) if conf_a else 0
        acc_b_pct = 100 * acc_b / len(conf_b) if conf_b else 0

        # Span agreement for this topic
        both_conf = [
            uid for uid in uids
            if anns_a[uid]["action"] == "confirm"
            and anns_b[uid]["action"] == "confirm"
        ]
        exact = 0
        relaxed = 0
        for uid in both_conf:
            sa = span_tuple(anns_a[uid])
            sb = span_tuple(anns_b[uid])
            if sa and sb:
                if sa == sb:
                    exact += 1
                    relaxed += 1
                elif spans_overlap(sa, sb):
                    relaxed += 1
        n_bc = len(both_conf) or 1  # avoid div by zero
        print(
            f"  {topic:<25} {n:>4} "
            f"{acc_a_pct:>5.1f}% {acc_b_pct:>5.1f}% "
            f"{trash_a:>4} {trash_b:>4} "
            f"{100*exact/n_bc:>6.1f}% {100*relaxed/n_bc:>6.1f}%"
        )


def print_disagreements(disagreements, anns_a, anns_b, sample,
                        max_show=20):
    """Print sample of disagreement cases."""
    if not disagreements:
        print("\n  No span disagreements.")
        return

    print(f"\n--- Disagreements ({len(disagreements)} total,"
          f" showing up to {max_show}) ---")
    for uid, dtype, sa, sb in disagreements[:max_show]:
        unit = sample[uid]
        sent = unit["sentence"]
        text_a = sent[sa[0]:sa[1]]
        text_b = sent[sb[0]:sb[1]]
        print(f"\n  unit {uid} [{dtype}] topic={unit['topic']}")
        print(f"    entity: {unit['entity']}")
        print(f"    sentence: {sent[:80]}")
        print(f"    A: \"{text_a}\" ({sa[0]}-{sa[1]})"
              f"  B: \"{text_b}\" ({sb[0]}-{sb[1]})")


def main():
    parser = argparse.ArgumentParser(
        description="Compute IAA for validation study"
    )
    parser.add_argument(
        "--a", default="A",
        help="Annotator A identifier"
    )
    parser.add_argument(
        "--b", default="B",
        help="Annotator B identifier"
    )
    args = parser.parse_args()

    ann_a_path = ANNOTATIONS_DIR / f"annotator_{args.a}.json"
    ann_b_path = ANNOTATIONS_DIR / f"annotator_{args.b}.json"

    print(f"Loading annotator {args.a}: {ann_a_path}")
    print(f"Loading annotator {args.b}: {ann_b_path}")

    anns_a = load_annotator(ann_a_path)
    anns_b = load_annotator(ann_b_path)
    sample = load_sample(SAMPLE_PATH)

    print("\n=== Per-Annotator Statistics ===")
    per_annotator_stats(anns_a, sample, args.a)
    per_annotator_stats(anns_b, sample, args.b)

    agreement = compute_agreement(anns_a, anns_b, sample)
    per_topic_breakdown(anns_a, anns_b, sample, agreement)
    print_disagreements(
        agreement["disagreements"], anns_a, anns_b, sample
    )


if __name__ == "__main__":
    main()
