import glob
import re
from pathlib import Path
from typing import Dict

from evaluator import understand_evaluation_output_filename


def parse_report(result_holder: Dict, report_file: Path) -> list:
    """
    Parses a single evaluation report file (.md) to extract key metrics.

    Returns a list of metric dictionaries, one for overall ("All") and one
    per topic.
    """
    with open(report_file, 'r') as f:
        content = f.read()

    results = []

    # Patterns for extracting metrics
    metrics = [
        "Exact Match F1",
        "Exact Match Precision",
        "Exact Match Recall",
        "Overlap Accuracy",
        "Avg Iou",
        "Total Examples",
    ]

    metric_patterns = {name: rf"- \*\*{name}\*\*: ([\d.]+)" for name in metrics}

    # Extract overall performance metrics (topic = "All")
    overall_section = re.search(
        r"## Overall Performance Metrics\n\n(.*?)(?:\n\n##|\Z)",
        content,
        re.DOTALL
    )

    if overall_section:
        metrics_text = overall_section.group(1)
        topic_metrics = {**result_holder, "Topic": "All"}

        for key, pattern in metric_patterns.items():
            match = re.search(pattern, metrics_text)
            if match:
                try:
                    value = float(match.group(1))
                    if key == "Total Examples":
                        topic_metrics[key] = int(value)
                    else:
                        topic_metrics[key] = f"{value:.3f}"
                except (ValueError, IndexError):
                    topic_metrics[key] = "N/A"
            else:
                topic_metrics[key] = "N/A"

        results.append(topic_metrics)

    # Extract per-topic performance metrics
    # Use lookahead to avoid consuming the next section marker
    topic_sections = re.finditer(
        r"## Performance for Topic: ([^\n]+)\n\n(.*?)(?=\n\n##|\Z)",
        content,
        re.DOTALL
    )

    for match in topic_sections:
        topic_name = match.group(1).strip()
        metrics_text = match.group(2)
        topic_metrics = {**result_holder, "Topic": topic_name}

        for key, pattern in metric_patterns.items():
            metric_match = re.search(pattern, metrics_text)
            if metric_match:
                try:
                    value = float(metric_match.group(1))
                    if key == "Total Examples":
                        topic_metrics[key] = int(value)
                    else:
                        topic_metrics[key] = f"{value:.3f}"
                except (ValueError, IndexError):
                    topic_metrics[key] = "N/A"
            else:
                topic_metrics[key] = "N/A"

        results.append(topic_metrics)

    return results


def report_spec(report_fname):
    # dataset name is <YYMMDD_hhmmss>.<topics>.<prompt_ver>
    report_spec = understand_evaluation_output_filename(report_fname)
    pipeline_name, dstamp, tstamp = report_spec['evaluation_id'].split('_')
    timestamp = f"{dstamp}_{tstamp}"
    dataset_name = f"{report_spec['generation_id']}.{report_spec['topics']}.{report_spec['gen_prompt_ver']}"
    return {
        'Pipeline': pipeline_name,
        'Dataset': dataset_name,
        'Timestamp': timestamp
    }


def aggregate_evaluation_reports():
    """Finds and parses all evaluation reports, then generates a summary table."""

    search_path = 'out/trigger_detection/evaluations/*.report.md'
    report_files = glob.glob(search_path)

    if not report_files:
        print("No evaluation report files found.")
        return None

    # Group reports by pipeline and dataset to find the latest one for each
    latest_reports = {}
    metrics_data = {}
    for report_file in report_files:
        p = Path(report_file)
        print(f'checking report file: {p.name}')
        spec = report_spec(p.name)
        print(spec)

        key = (spec['Pipeline'], spec['Dataset'])

        if key not in latest_reports or spec['Timestamp'] > \
                latest_reports[key].name.removesuffix('.report.md').split('_')[-1]:  # noqa: E501
            latest_reports[key] = p
        metrics_data[key] = spec

    # Parse all reports and flatten the results
    # Each report now returns a list of metrics (one per topic)
    all_data = []
    for metrics_holder, filename in latest_reports.items():
        topic_metrics_list = parse_report(
            metrics_data[metrics_holder],
            filename
        )
        all_data.extend(topic_metrics_list)

    # Filter out entries where no metrics were found
    all_data = [d for d in all_data if "Exact Match F1" in d]

    if not all_data:
        print("Could not extract data from any report files.")
        return None

    # Find max F1 for each (dataset, topic) combination for bolding
    max_f1_per_topic = {}
    for data in all_data:
        key = (data.get('Dataset', ''), data.get('Topic', ''))
        try:
            f1 = float(data['Exact Match F1'])
            if key not in max_f1_per_topic or f1 > max_f1_per_topic[key]:
                max_f1_per_topic[key] = f1
        except (ValueError, TypeError):
            continue

    # Apply bolding to best F1 per (dataset, topic)
    for data in all_data:
        key = (data.get('Dataset', ''), data.get('Topic', ''))
        try:
            f1 = float(data['Exact Match F1'])
            if max_f1_per_topic.get(key) == f1:
                data['Exact Match F1'] = f"**{data['Exact Match F1']}**"
        except (ValueError, TypeError):
            continue

    # Sort data by Topic -> Pipeline -> Dataset
    all_data.sort(key=lambda x: (
        x.get('Topic', ''),
        x.get('Pipeline', ''),
        x.get('Dataset', '')
    ))

    # Build Markdown table
    headers = [
        "Topic", "Pipeline", "Dataset", "Exact Match F1",
        "Exact Match Precision", "Exact Match Recall", "Overlap Accuracy",
        "Avg Iou", "Total Examples"
    ]
    header_line = "| " + " | ".join(headers) + " |"
    separator_line = "| " + " | ".join(['---'] * len(headers)) + " |"

    rows = [header_line, separator_line]
    for data in all_data:
        row = ["|"]
        for header in headers:
            row.append(f" {data.get(header, 'N/A')} |")
        rows.append("".join(row))

    return "\n".join(rows)


def create_readme_with_table(table: str):
    """Creates or updates the README in the prediction directory with the table."""

    readme_path = Path('trigger_detection/prediction/README.md')

    title = "# Prediction Pipeline Evaluation Summary\n\n"
    description = (
        "This table summarizes the performance of various prediction "
        "pipelines on different silver standard datasets, broken down by "
        "topic.\n\n"
        "**Note**: Best F1 scores per (dataset, topic) combination are "
        "highlighted in **bold**.\n\n"
    )

    content = title + description + table

    readme_path.write_text(content)
    print(f"Successfully created/updated {readme_path}")


if __name__ == '__main__':
    summary_table = aggregate_evaluation_reports()
    if summary_table:
        create_readme_with_table(summary_table)
