"""
Generalized tool for computing intersection/union of two silver standard
JSONL files.

This script takes two JSONL files containing trigger detection predictions
and can either:
- Find examples where both models agree (intersection mode)
- Combine all examples from both models (union mode)

Usage:
    python -m trigger_detection.generation.intersect_silver \
        --file1 path/to/first.jsonl \
        --file2 path/to/second.jsonl \
        --mode union \
        --match-mode overlapping \
        --score-strategy max \
        --report
"""

import argparse
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple, Optional


def load_jsonl(file_path: Path) -> Dict[Tuple[int, int], dict]:
    """
    Load JSONL file and index by (doc_id, step_id).

    Args:
        file_path: Path to JSONL file

    Returns:
        Dictionary keyed by (doc_id, step_id) with entry data as values
    """
    data = {}
    with open(file_path, 'r') as f:
        for line_num, line in enumerate(f, 1):
            try:
                entry = json.loads(line.strip())
                key = (entry['doc_id'], entry['step_id'])
                if key in data:
                    print(f"⚠️  Warning: Duplicate key {key} in {file_path.name}, "
                          f"keeping first occurrence")
                else:
                    data[key] = entry
            except json.JSONDecodeError as e:
                print(f"❌ Error parsing line {line_num} in {file_path.name}: {e}")
            except KeyError as e:
                print(f"❌ Missing required field {e} on line {line_num} "
                      f"in {file_path.name}")

    print(f"✅ Loaded {len(data)} entries from {file_path.name}")
    return data


def spans_overlap(span1: dict, span2: dict) -> Tuple[bool, int]:
    """
    Check if two spans overlap.

    Args:
        span1: First span dict with 'start' and 'end'
        span2: Second span dict with 'start' and 'end'

    Returns:
        Tuple of (overlaps: bool, overlap_size: int)
    """
    s1, e1 = span1['start'], span1['end']
    s2, e2 = span2['start'], span2['end']

    overlap_start = max(s1, s2)
    overlap_end = min(e1, e2)
    overlap_size = max(0, overlap_end - overlap_start)

    return overlap_size > 0, overlap_size


def spans_exact_match(span1: dict, span2: dict) -> bool:
    """Check if two spans are exactly the same."""
    return (span1['start'] == span2['start'] and
            span1['end'] == span2['end'])


def check_match(entry1: dict, entry2: dict, match_mode: str
                ) -> Tuple[bool, str]:
    """
    Check if two entries match based on the specified mode.

    Args:
        entry1: First entry
        entry2: Second entry
        match_mode: 'exact', 'overlapping', or 'same-sentence'

    Returns:
        Tuple of (matches: bool, agreement_type: str)
    """
    if match_mode == 'same-sentence':
        return True, 'same_sentence'

    span1 = entry1['span']
    span2 = entry2['span']

    if match_mode == 'exact':
        if spans_exact_match(span1, span2):
            return True, 'exact_match'
        return False, 'no_match'

    elif match_mode == 'overlapping':
        overlaps, _ = spans_overlap(span1, span2)
        if overlaps:
            if spans_exact_match(span1, span2):
                return True, 'exact_match'
            return True, 'partial_overlap'
        return False, 'no_match'

    else:
        raise ValueError(f"Unknown match mode: {match_mode}")


def select_entry(entry1: dict, entry2: dict, strategy: str) -> Tuple[dict, str]:
    """
    Select which entry to keep based on score strategy.

    Args:
        entry1: First entry
        entry2: Second entry
        strategy: 'max', 'min', or 'average'

    Returns:
        Tuple of (selected_entry: dict, selection_reason: str)
    """
    conf1 = entry1.get('confidence', 0.5)
    conf2 = entry2.get('confidence', 0.5)

    if strategy == 'max':
        if conf1 >= conf2:
            return entry1.copy(), f'higher_confidence (file1: {conf1:.3f} >= file2: {conf2:.3f})'
        else:
            return entry2.copy(), f'higher_confidence (file2: {conf2:.3f} > file1: {conf1:.3f})'

    elif strategy == 'min':
        if conf1 <= conf2:
            return entry1.copy(), f'lower_confidence (file1: {conf1:.3f} <= file2: {conf2:.3f})'
        else:
            return entry2.copy(), f'lower_confidence (file2: {conf2:.3f} < file1: {conf1:.3f})'

    elif strategy == 'average':
        # Create averaged entry
        avg_entry = entry1.copy()
        avg_entry['confidence'] = (conf1 + conf2) / 2

        # Average scores if they exist
        if 'scores' in entry1 and 'scores' in entry2:
            avg_entry['scores'] = {}
            for key in entry1['scores'].keys():
                if key in entry2['scores']:
                    avg_entry['scores'][key] = (
                        entry1['scores'][key] + entry2['scores'][key]
                    ) / 2

        return avg_entry, f'averaged (file1: {conf1:.3f}, file2: {conf2:.3f})'

    else:
        raise ValueError(f"Unknown strategy: {strategy}")


def extract_model_name(entry: dict, file_path: Path) -> str:
    """
    Extract model name from entry or filename.

    Args:
        entry: JSONL entry (may contain model info in various fields)
        file_path: Path to the file

    Returns:
        Model name string
    """
    # Try to extract from common metadata fields
    if 'model_name' in entry:
        return entry['model_name']

    # Fall back to parsing filename
    # Expected format: model-name_timestamp.params.jsonl
    filename = file_path.stem  # Remove .jsonl
    parts = filename.split('_')
    if parts:
        # Take first part as model name
        return parts[0]

    return file_path.stem


def compute_intersection(
    data1: Dict[Tuple[int, int], dict],
    data2: Dict[Tuple[int, int], dict],
    file1_path: Path,
    file2_path: Path,
    match_mode: str,
    score_strategy: str
) -> List[dict]:
    """
    Compute intersection of two datasets.

    Args:
        data1: First dataset indexed by (doc_id, step_id)
        data2: Second dataset indexed by (doc_id, step_id)
        file1_path: Path to first file (for model name extraction)
        file2_path: Path to second file (for model name extraction)
        match_mode: Matching mode
        score_strategy: Score selection strategy

    Returns:
        List of intersection entries with metadata
    """
    intersection = []

    # Find common keys
    common_keys = set(data1.keys()) & set(data2.keys())
    print(f"🔍 Found {len(common_keys)} common (doc_id, step_id) pairs")

    # Track statistics
    stats = defaultdict(int)

    for key in sorted(common_keys):
        entry1 = data1[key]
        entry2 = data2[key]

        # Check if they match according to the match mode
        matches, agreement_type = check_match(entry1, entry2, match_mode)

        if not matches:
            stats['no_match'] += 1
            continue

        stats[agreement_type] += 1

        # Select entry based on strategy
        selected, selection_reason = select_entry(
            entry1, entry2, score_strategy
        )
        selected_from = 'file1' if selected.get('confidence', 0) == entry1.get('confidence', 0) and selection_reason.startswith('higher') else 'file2'
        if 'averaged' in selection_reason:
            selected_from = 'both'

        # Compute overlap size
        _, overlap_size = spans_overlap(entry1['span'], entry2['span'])

        # Extract model names
        model1 = extract_model_name(entry1, file1_path)
        model2 = extract_model_name(entry2, file2_path)

        # Add intersection metadata
        selected['intersection_metadata'] = {
            'file1_model': model1,
            'file2_model': model2,
            'file1_span': entry1['span'],
            'file2_span': entry2['span'],
            'file1_confidence': entry1.get('confidence', None),
            'file2_confidence': entry2.get('confidence', None),
            'file1_scores': entry1.get('scores', None),
            'file2_scores': entry2.get('scores', None),
            'overlap_chars': overlap_size,
            'agreement_type': agreement_type,
            'selected_from': selected_from,
            'selection_reason': selection_reason,
            'match_mode': match_mode,
            'score_strategy': score_strategy,
        }

        intersection.append(selected)

    print(f"✅ Found {len(intersection)} matching entries")
    print(f"📊 Agreement breakdown: {dict(stats)}")

    return intersection


def compute_union(
    data1: Dict[Tuple[int, int], dict],
    data2: Dict[Tuple[int, int], dict],
    file1_path: Path,
    file2_path: Path,
    match_mode: str,
    score_strategy: str
) -> Tuple[List[dict], dict]:
    """
    Compute union of two datasets (merge all entries).

    For common keys, apply matching logic and selection strategy.
    For unique keys, include them directly with single-source metadata.

    Args:
        data1: First dataset indexed by (doc_id, step_id)
        data2: Second dataset indexed by (doc_id, step_id)
        file1_path: Path to first file (for model name extraction)
        file2_path: Path to second file (for model name extraction)
        match_mode: Matching mode
        score_strategy: Score selection strategy

    Returns:
        Tuple of (merged entries list, statistics dict)
    """
    union = []
    stats = defaultdict(int)

    # Find common and unique keys
    keys1 = set(data1.keys())
    keys2 = set(data2.keys())
    common_keys = keys1 & keys2
    only_file1 = keys1 - keys2
    only_file2 = keys2 - keys1

    print(f"🔍 Found {len(common_keys)} common (doc_id, step_id) pairs")
    print(f"🔍 Found {len(only_file1)} entries only in file1")
    print(f"🔍 Found {len(only_file2)} entries only in file2")

    # Extract model names for metadata
    model1 = extract_model_name(
        list(data1.values())[0] if data1 else {},
        file1_path
    )
    model2 = extract_model_name(
        list(data2.values())[0] if data2 else {},
        file2_path
    )

    # Process common keys (same as intersection)
    for key in sorted(common_keys):
        entry1 = data1[key]
        entry2 = data2[key]

        # Check if they match according to the match mode
        matches, agreement_type = check_match(entry1, entry2, match_mode)

        if not matches:
            stats['no_match'] += 1
            # Skip disagreements - don't include them in union output
            continue

        stats[agreement_type] += 1

        # Select entry based on strategy
        selected, selection_reason = select_entry(
            entry1, entry2, score_strategy
        )
        selected_from = 'file1' if (
            selected.get('confidence', 0) == entry1.get('confidence', 0) and
            selection_reason.startswith('higher')
        ) else 'file2'
        if 'averaged' in selection_reason:
            selected_from = 'both'

        # Compute overlap size
        _, overlap_size = spans_overlap(entry1['span'], entry2['span'])

        # Add intersection metadata (same as intersection mode)
        selected['union_metadata'] = {
            'source': 'both',
            'file1_model': model1,
            'file2_model': model2,
            'file1_span': entry1['span'],
            'file2_span': entry2['span'],
            'file1_confidence': entry1.get('confidence', None),
            'file2_confidence': entry2.get('confidence', None),
            'file1_scores': entry1.get('scores', None),
            'file2_scores': entry2.get('scores', None),
            'overlap_chars': overlap_size,
            'agreement_type': agreement_type,
            'selected_from': selected_from,
            'selection_reason': selection_reason,
            'match_mode': match_mode,
            'score_strategy': score_strategy,
        }

        union.append(selected)

    # Add entries only in file1
    for key in sorted(only_file1):
        entry = data1[key].copy()
        entry['union_metadata'] = {
            'source': 'file1_only',
            'model': model1,
            'note': 'Not present in file2'
        }
        union.append(entry)
        stats['file1_only'] += 1

    # Add entries only in file2
    for key in sorted(only_file2):
        entry = data2[key].copy()
        entry['union_metadata'] = {
            'source': 'file2_only',
            'model': model2,
            'note': 'Not present in file1'
        }
        union.append(entry)
        stats['file2_only'] += 1

    print(f"✅ Merged {len(union)} total entries")
    print(f"📊 Breakdown: {dict(stats)}")

    return union, stats


def generate_report(
    data1: Dict[Tuple[int, int], dict],
    data2: Dict[Tuple[int, int], dict],
    result: List[dict],
    file1_path: Path,
    file2_path: Path,
    output_path: Path,
    match_mode: str,
    score_strategy: str,
    mode: str = 'intersection'
) -> str:
    """Generate markdown report with statistics."""

    title = "Intersection" if mode == 'intersection' else "Union (Merge)"
    report = f"""# Silver Data {title} Report

Generated: {datetime.now().isoformat()}

## Input Files

- **File 1**: `{file1_path}`
  - Entries: {len(data1)}

- **File 2**: `{file2_path}`
  - Entries: {len(data2)}

## Configuration

- **Mode**: `{mode}`
- **Match Mode**: `{match_mode}`
- **Score Strategy**: `{score_strategy}`

## Results

"""

    common_sentences = len(set(data1.keys()) & set(data2.keys()))
    report += f"- **Common Sentences**: {common_sentences}\n"

    if mode == 'intersection':
        report += f"- **Intersection Size**: {len(result)}\n"
        if common_sentences > 0:
            report += (
                f"- **Intersection Rate**: "
                f"{len(result) / common_sentences * 100:.1f}% "
                f"(of common sentences)\n"
            )
        metadata_key = 'intersection_metadata'
    else:  # union
        report += f"- **Total Merged Entries**: {len(result)}\n"
        only_file1 = len(set(data1.keys()) - set(data2.keys()))
        only_file2 = len(set(data2.keys()) - set(data1.keys()))
        report += f"- **File1-only entries**: {only_file1}\n"
        report += f"- **File2-only entries**: {only_file2}\n"
        metadata_key = 'union_metadata'

    # Count by source/agreement type
    source_counts = defaultdict(int)
    agreement_counts = defaultdict(int)

    for entry in result:
        if metadata_key in entry:
            metadata = entry[metadata_key]
            source = metadata.get('source', 'unknown')
            source_counts[source] += 1

            if 'agreement_type' in metadata:
                agreement_type = metadata['agreement_type']
                agreement_counts[agreement_type] += 1

    report += f"\n## Source Breakdown\n\n"
    for source, count in sorted(source_counts.items()):
        percentage = count / len(result) * 100 if result else 0
        report += f"- **{source}**: {count} ({percentage:.1f}%)\n"

    if agreement_counts:
        report += f"\n## Agreement Breakdown (for common entries)\n\n"
        for agreement_type, count in sorted(agreement_counts.items()):
            percentage = (
                count / sum(agreement_counts.values()) * 100
                if agreement_counts else 0
            )
            report += f"- **{agreement_type}**: {count} ({percentage:.1f}%)\n"

    report += f"\n## Output\n\n- **Output File**: `{output_path}`\n"

    return report


def main():
    parser = argparse.ArgumentParser(
        description='Compute intersection or union of two silver standard '
                    'JSONL files',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Intersection: only matching entries (default)
  python -m trigger_detection.generation.intersect_silver \\
      --file1 data/model1.jsonl \\
      --file2 data/model2.jsonl

  # Union: merge all entries from both files
  python -m trigger_detection.generation.intersect_silver \\
      --file1 data/model1.jsonl \\
      --file2 data/model2.jsonl \\
      --mode union \\
      --report

  # Exact match intersection with report
  python -m trigger_detection.generation.intersect_silver \\
      --file1 data/model1.jsonl \\
      --file2 data/model2.jsonl \\
      --match-mode exact \\
      --report

  # Union with average scores
  python -m trigger_detection.generation.intersect_silver \\
      --file1 data/model1.jsonl \\
      --file2 data/model2.jsonl \\
      --mode union \\
      --score-strategy average \\
      --output data/ensemble.jsonl
        """
    )

    parser.add_argument(
        '--file1',
        type=Path,
        required=True,
        help='Path to first JSONL file'
    )
    parser.add_argument(
        '--file2',
        type=Path,
        required=True,
        help='Path to second JSONL file'
    )
    parser.add_argument(
        '--output',
        type=Path,
        help='Output path (auto-generated if not specified)'
    )
    parser.add_argument(
        '--mode',
        choices=['intersection', 'union'],
        default='intersection',
        help='Operation mode: intersection (only matching) or union '
             '(merge all) (default: intersection)'
    )
    parser.add_argument(
        '--match-mode',
        choices=['exact', 'overlapping', 'same-sentence'],
        default='overlapping',
        help='Matching mode for determining agreement (default: overlapping)'
    )
    parser.add_argument(
        '--score-strategy',
        choices=['max', 'min', 'average'],
        default='max',
        help='Score selection strategy (default: max)'
    )
    parser.add_argument(
        '--report',
        action='store_true',
        help='Generate markdown report'
    )

    args = parser.parse_args()

    # Validate input files
    if not args.file1.exists():
        print(f"❌ Error: File not found: {args.file1}")
        return 1
    if not args.file2.exists():
        print(f"❌ Error: File not found: {args.file2}")
        return 1
    # validate input files are generated from the same config
    # files are named as <generator>_<date>_<time>.<topics>.<pver>_<threshold>.jsonl
    # and we need to make sure that <topics>, <pver>, and <threshold> are the same
    def extract_config_parts(file_path: Path) -> Optional[Tuple[str, str, str]]:
        filename = file_path.stem  # Remove .jsonl
        parts = filename.split('_')
        print(parts)
        if len(parts) < 3:
            return None
        config_part = parts[2]  # <date>_<time>.<topics>.<pver>_<threshold>
        config_parts = config_part.split('.')
        if len(config_parts) < 3:
            return None
        topics = config_parts[1]
        pver = config_parts[2]
        threshold = parts[3]
        return (topics, pver, threshold)
    config1 = extract_config_parts(args.file1)
    config2 = extract_config_parts(args.file2)
    if config1 is None or config2 is None:
        print(f"❌ Error: Unable to extract config parts from filenames.")
        return 1
    if config1 != config2:
        print(f"❌ Error: Input files have different generation configurations:")
        print(f"   File 1 config: topics={config1[0]}, pver={config1[1]}, threshold={config1[2]}")
        print(f"   File 2 config: topics={config2[0]}, pver={config2[1]}, threshold={config2[2]}")
        return 1

    # Generate output path if not specified
    if args.output is None:
        model1 = args.file1.stem.split('_')[0]
        model2 = args.file2.stem.split('_')[0]
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')

        # Use different prefix based on mode
        prefix = args.mode
        generator_name = f"{prefix}-{args.match_mode}-{args.score_strategy}-{model1}-{model2}"
        output_filename = f"{generator_name}_{timestamp}.{config1[0]}.{config1[1]}_{config1[2]}.jsonl"
        args.output = args.file1.parent / output_filename

    operation = "union" if args.mode == 'union' else "intersection"
    print(f"🚀 Starting {operation} computation")
    print(f"📁 File 1: {args.file1}")
    print(f"📁 File 2: {args.file2}")
    print(f"💾 Output: {args.output}")
    print(f"🔧 Mode: {args.mode}")
    print(f"🔧 Match mode: {args.match_mode}")
    print(f"🔧 Score strategy: {args.score_strategy}")
    print()

    # Load data
    data1 = load_jsonl(args.file1)
    data2 = load_jsonl(args.file2)

    # Compute intersection or union based on mode
    if args.mode == 'union':
        result, _ = compute_union(
            data1, data2,
            args.file1, args.file2,
            args.match_mode, args.score_strategy
        )
    else:  # intersection
        result = compute_intersection(
            data1, data2,
            args.file1, args.file2,
            args.match_mode, args.score_strategy
        )

    # Write output
    print(f"\n💾 Writing {len(result)} entries to {args.output}")
    with open(args.output, 'w') as f:
        for entry in result:
            f.write(json.dumps(entry) + '\n')

    print(f"✅ Done! Output written to {args.output}")

    # Generate report if requested
    if args.report:
        report = generate_report(
            data1, data2, result,
            args.file1, args.file2, args.output,
            args.match_mode, args.score_strategy, args.mode
        )
        report_path = args.output.with_suffix('.md')
        with open(report_path, 'w') as f:
            f.write(report)
        print(f"📊 Report written to {report_path}")
        print("\n" + report)

    return 0


if __name__ == '__main__':
    exit(main())
