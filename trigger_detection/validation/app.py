"""
Minimal Flask app for trigger verification annotation.

Usage:
    cd /path/to/dissertation
    ~/anaconda3/envs/poem/bin/python -m trigger_detection.validation.app \
        --annotator A
"""

import argparse
import json
from datetime import datetime
from pathlib import Path

from flask import Flask, jsonify, render_template, request

_BASE = Path(__file__).parent.parent.parent
DATA_PATH = _BASE / "data" / "validation" / "validation_input.jsonl"
ANNOTATIONS_DIR = _BASE / "data" / "validation"

app = Flask(
    __name__,
    template_folder=str(
        Path(__file__).parent / "templates"
    ),
)


def get_annotations_path(annotator_id):
    return ANNOTATIONS_DIR / f"annotator_{annotator_id}.json"


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/data")
def get_data():
    with open(DATA_PATH) as f:
        data = [json.loads(line) for line in f if line.strip()]
    return jsonify(data)


@app.route("/api/annotations/<annotator_id>")
def get_annotations(annotator_id):
    path = get_annotations_path(annotator_id)
    if path.exists():
        with open(path) as f:
            return jsonify(json.load(f))
    return jsonify({
        "annotator_id": annotator_id,
        "started": datetime.now().isoformat(),
        "annotations": {},
    })


@app.route("/api/save", methods=["POST"])
def save_annotation():
    payload = request.json
    annotator_id = payload["annotator_id"]
    path = get_annotations_path(annotator_id)

    # Load existing or create new
    if path.exists():
        with open(path) as f:
            data = json.load(f)
    else:
        data = {
            "annotator_id": annotator_id,
            "started": datetime.now().isoformat(),
            "annotations": {},
        }

    # Save annotation keyed by unit_id (string key for JSON)
    unit_id = str(payload["unit_id"])
    data["annotations"][unit_id] = {
        "unit_id": payload["unit_id"],
        "action": payload["action"],
        "selected_tokens": payload["selected_tokens"],
        "selected_span": payload["selected_span"],
        "changed": payload["changed"],
        "time_ms": payload["time_ms"],
        "timestamp": datetime.now().isoformat(),
    }
    data["last_updated"] = datetime.now().isoformat()
    data["completed_count"] = len(data["annotations"])

    ANNOTATIONS_DIR.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2)

    return jsonify({"status": "ok", "saved": len(data["annotations"])})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Trigger verification annotation tool"
    )
    parser.add_argument(
        "--annotator", "-a", required=True,
        help="Annotator ID (e.g., A, B)"
    )
    parser.add_argument(
        "--port", "-p", type=int, default=5000,
        help="Port to serve on (default: 5000)"
    )
    args = parser.parse_args()

    print(f"Starting annotation tool for annotator: {args.annotator}")
    print(f"Open http://localhost:{args.port}/?annotator={args.annotator}")
    app.run(host="0.0.0.0", debug=False, port=args.port)
