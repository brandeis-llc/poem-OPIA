import glob
import re
from pathlib import Path

def parse_report(report_file: Path) -> dict:
    """Parses a single evaluation report file (.md) to extract key metrics."""
    
    # Filename format: <pipeline>_<dataset>_<timestamp>.report.md
    name_parts = report_file.name.removesuffix('.report.md').split('_')
    
    if len(name_parts) < 3:
        print(f"Warning: Skipping file with unexpected name format: {report_file.name}")
        return {}

    pipeline_name = name_parts[0]
    # Dataset name can contain underscores, so we join the middle parts
    dataset_name = '_'.join(name_parts[1:-2])
    
    metrics = {
        "Pipeline": pipeline_name,
        "Dataset": dataset_name,
    }

    with open(report_file, 'r') as f:
        content = f.read()

    # Use regex to find metrics in the "Overall Performance" section
    overall_performance_section = re.search(r"## Overall Performance Metrics\n\n(.*?)\n\n##", content, re.DOTALL)
    
    if overall_performance_section:
        metrics_text = overall_performance_section.group(1)
        
        patterns = {
            "Exact Match F1": r"- \*\*Exact Match F1\*\*: ([\d.]+)",
            "Exact Match Precision": r"- \*\*Exact Match Precision\*\*: ([\d.]+)",
            "Exact Match Recall": r"- \*\*Exact Match Recall\*\*: ([\d.]+)",
            "Avg Iou": r"- \*\*Avg Iou\*\*: ([\d.]+)",
            "Total Examples": r"- \*\*Total Examples\*\*: ([\d]+)",
        }

        for key, pattern in patterns.items():
            match = re.search(pattern, metrics_text)
            if match:
                try:
                    value = float(match.group(1))
                    if key == "Total Examples":
                        metrics[key] = int(value)
                    else:
                        metrics[key] = f"{value:.3f}"
                except (ValueError, IndexError):
                    metrics[key] = "N/A"
            else:
                metrics[key] = "N/A"

    return metrics


def aggregate_evaluation_reports():
    """Finds and parses all evaluation reports, then generates a summary table."""
    
    search_path = 'out/trigger_detection/evaluations/*.report.md'
    report_files = glob.glob(search_path)

    if not report_files:
        print("No evaluation report files found.")
        return None

    all_data = [parse_report(Path(file)) for file in report_files]
    
    # Filter out entries where no metrics were found
    all_data = [d for d in all_data if "Exact Match F1" in d]

    if not all_data:
        print("Could not extract data from any report files.")
        return None

    # Sort data
    all_data.sort(key=lambda x: (x.get('Pipeline', ''), x.get('Dataset', '')))

    # Build Markdown table
    headers = [
        "Pipeline", "Dataset", "Exact Match F1", "Exact Match Precision", 
        "Exact Match Recall", "Avg Iou", "Total Examples"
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
    description = "This table summarizes the performance of various prediction pipelines on different silver standard datasets.\n\n"
    
    content = title + description + table
    
    readme_path.write_text(content)
    print(f"Successfully created/updated {readme_path}")


if __name__ == '__main__':
    summary_table = aggregate_evaluation_reports()
    if summary_table:
        create_readme_with_table(summary_table)
