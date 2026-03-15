"""
Dataset loaders for OpenPI and other procedural datasets.

Provides unified, object-oriented interfaces for loading
different dataset versions.
"""
import collections
import json
import os
from pathlib import Path
from typing import Union

from .models import (
    Dataset,
    Document,
    Step,
    Transformation,
    Entity,
)

PROJECT_ROOT = Path(__file__).parent.parent

# Configurable via OPENPI_DATASET_PATH environment variable
OPENPI_DATASET_BASEPATH = Path(
    os.environ.get(
        "OPENPI_DATASET_PATH",
        str(PROJECT_ROOT / "external" / "openpi-dataset"),
    )
)


def _check_dataset_path(path: Path, name: str):
    """Raise a clear error when an external dataset is missing."""
    if not path.exists():
        raise FileNotFoundError(
            f"{name} not found at {path}. "
            f"Download it and set the {name.upper().replace(' ', '_')}"
            f"_PATH environment variable, or place it at {path}."
        )


class OpenPiLoader(object):
    """
    A loader for the OpenPI dataset, providing a unified,
    object-oriented interface for different versions.
    """

    def read_dev(self):
        raise NotImplementedError

    def read_test(self):
        raise NotImplementedError

    def read_train(self):
        raise NotImplementedError


class OpenPIDatasetV1(OpenPiLoader):
    DATASET_PATH = OPENPI_DATASET_BASEPATH / "data" / "gold"

    def _merge_jsonl_files(self, split_dir: Union[str, Path]):
        """
        Merges the split JSONL files from the v1 dataset into a
        single stream of records.
        """
        _check_dataset_path(
            self.DATASET_PATH, "OpenPI dataset",
        )
        q_meta_path = (
            self.DATASET_PATH / split_dir
            / "id_question_metadata.jsonl"
        )
        a_meta_path = (
            self.DATASET_PATH / split_dir
            / "id_answers_metadata.jsonl"
        )

        with open(q_meta_path) as qf, open(a_meta_path) as af:
            for q_line, a_line in zip(qf, af):
                q_json = json.loads(q_line)
                a_json = json.loads(a_line)
                assert (
                    q_json["id"] == a_json["id"]
                ), (
                    f"Mismatched IDs: "
                    f"{q_json['id']} vs {a_json['id']}"
                )
                q_json.update(a_json)
                yield q_json

    @staticmethod
    def _to_dataset(merged_jsons) -> Dataset:
        """Convert merged JSON records into a Dataset object."""
        docs = Dataset(documents={})
        doc_map = {}

        for record in merged_jsons:
            goal_str, step_id_str = record["id"].split("||")
            goal_str = (
                goal_str.split("/")[-1].replace("-", " ")
            )

            if goal_str not in doc_map:
                doc_id = len(docs.documents) + 1
                doc_map[goal_str] = doc_id
                d = Document(
                    goal=goal_str,
                    topic=record["question_metadata"]["topic"],
                    steps={},
                )
                docs.documents[doc_id] = d
            else:
                doc_id = doc_map[goal_str]
                d = docs.documents[doc_id]

            transformations = [
                Transformation(
                    entity=Entity(
                        text=a["entity"], attribute=a["attr"],
                    ),
                    attribute=a["attr"],
                    before=a["before"],
                    after=a["after"],
                )
                for a in record["answers_metadata"]
            ]

            step_text = record["question_metadata"].get(
                "query", "",
            )
            step = Step(
                text=step_text,
                transformations=transformations,
            )
            d.steps[int(step_id_str)] = step

        return docs

    def read_dev(self):
        return self._to_dataset(
            self._merge_jsonl_files("dev"),
        )

    def read_test(self):
        return self._to_dataset(
            self._merge_jsonl_files("test"),
        )

    def read_train(self):
        return self._to_dataset(
            self._merge_jsonl_files("train"),
        )


class OpenPIDatasetV2(OpenPiLoader):
    DATASET_PATH = OPENPI_DATASET_BASEPATH / "v2.0" / "data"
    TRAIN_PATH = DATASET_PATH / (
        "train-data-reformatted-v4_pred-salience-gpt-4.json"
    )
    DEV_PATH = DATASET_PATH / (
        "dev-data-reformatted-v4_pred-salience-gpt-4.json"
    )
    TEST_PATH = DATASET_PATH / (
        "test-data-reformatted-v4_pred-salience-gpt-4.json"
    )

    @staticmethod
    def _to_dataset(json_path) -> Dataset:
        _check_dataset_path(json_path, "OpenPI v2 dataset")
        docs = Dataset(documents={})
        with open(json_path) as f:
            data = json.load(f)
            for id_str, doc_data in data.items():
                doc_id = int(id_str)
                doc = Document(
                    goal=doc_data["goal"],
                    topic=doc_data["topics"],
                    steps={},
                )
                docs.documents[doc_id] = doc

                for state in doc_data["states"]:
                    entity = Entity(
                        text=state["entity"], attribute="",
                    )
                    for stepid_str, step_data in (
                        state["answers"].items()
                    ):
                        step_id = int(
                            stepid_str.replace("step", ""),
                        )

                        if step_id not in doc.steps:
                            doc.steps[step_id] = Step(
                                text=doc_data["steps"][
                                    step_id - 1
                                ],
                                transformations=[],
                            )

                        for attr_data in step_data.get(
                            "attributes", [],
                        ):
                            transformation = Transformation(
                                entity=entity,
                                attribute=attr_data[
                                    "attribute"
                                ],
                                before=attr_data["before"],
                                after=attr_data["after"],
                            )
                            doc.steps[
                                step_id
                            ].transformations.append(
                                transformation,
                            )
        return docs

    def read_dev(self):
        return self._to_dataset(self.DEV_PATH)

    def read_train(self):
        return self._to_dataset(self.TRAIN_PATH)

    def read_test(self):
        return self._to_dataset(self.TEST_PATH)


def print_dataset_stats(dataset: Dataset, name: str):
    """Print statistics for a dataset."""
    total_steps = sum(
        len(doc.steps)
        for doc in dataset.documents.values()
    )
    print(f"{name}:")
    print(f"  Documents: {len(dataset.documents)}")
    print(
        f"  Concrete Documents: "
        f"{sum(doc.is_concrete for doc in dataset.documents.values())}"
    )
    print(f"  Total steps: {total_steps}")

    step_counts = [
        len(doc.steps)
        for doc in dataset.documents.values()
    ]
    if step_counts:
        print(
            f"  Steps per doc: min={min(step_counts)}, "
            f"max={max(step_counts)}, "
            f"avg={sum(step_counts)/len(step_counts):.1f}"
        )

    topic_stats = collections.defaultdict(
        lambda: collections.defaultdict(int),
    )
    for doc in dataset.documents.values():
        topic = doc.topic
        topic_stats[topic]["docs"] += 1
        topic_stats[topic]["steps"] += len(doc.steps)
        if doc.is_concrete:
            topic_stats[topic]["concrete_docs"] += 1
            topic_stats[topic]["concrete_steps"] += (
                len(doc.steps)
            )

    print("  Steps by topic and concreteness:")
    for topic, stats in topic_stats.items():
        print(
            f"    {topic}: {stats['steps']} steps "
            f"({stats['concrete_steps']} concrete), "
            f"({stats['docs']} docs "
            f"({stats['concrete_docs']} concrete), "
            f"{stats['steps']/stats['docs']:.1f} avg/doc)"
        )


if __name__ == "__main__":
    import argparse
    import sys

    parser = argparse.ArgumentParser(
        description="OpenPI Dataset Statistics and Information.",
    )
    parser.add_argument(
        '--titles', action='store_true',
        help='Print document titles, step counts, and topics.',
    )
    parser.add_argument(
        '--versions', nargs='+', default=['v1', 'v2'],
        choices=['v1', 'v1.1', 'v2'],
        help='Filter dataset versions.',
    )
    args = parser.parse_args()

    def print_titles(dataset: Dataset):
        for doc in dataset.documents.values():
            print(
                f'"{doc.goal}"\t'
                f'"{len(doc.steps)}"\t'
                f'"{doc.topic}"'
            )

    if args.titles:
        if 'v1' in args.versions or 'v1.1' in args.versions:
            v1_loader = OpenPIDatasetV1()
            try:
                print_titles(v1_loader.read_train())
                print_titles(v1_loader.read_dev())
                print_titles(v1_loader.read_test())
            except FileNotFoundError as e:
                print(
                    f"Error loading OpenPI v1 data: {e}",
                    file=sys.stderr,
                )

        if 'v2' in args.versions:
            v2_loader = OpenPIDatasetV2()
            try:
                print_titles(v2_loader.read_train())
                print_titles(v2_loader.read_dev())
                print_titles(v2_loader.read_test())
            except FileNotFoundError as e:
                print(
                    f"Error loading OpenPI v2 data: {e}",
                    file=sys.stderr,
                )
    else:
        print("OpenPI Dataset Statistics")
        print("=" * 50)

        if 'v1' in args.versions or 'v1.1' in args.versions:
            print("\n--- OpenPI v1 ---")
            v1_loader = OpenPIDatasetV1()
            try:
                train_v1 = v1_loader.read_train()
                print_dataset_stats(train_v1, "Train")
                dev_v1 = v1_loader.read_dev()
                print_dataset_stats(dev_v1, "Dev")
                test_v1 = v1_loader.read_test()
                print_dataset_stats(test_v1, "Test")
            except FileNotFoundError as e:
                print(
                    f"OpenPI v1 files not found: {e}",
                    file=sys.stderr,
                )

        if 'v2' in args.versions:
            print("\n--- OpenPI v2 ---")
            v2_loader = OpenPIDatasetV2()
            try:
                train_v2 = v2_loader.read_train()
                print_dataset_stats(train_v2, "Train")
                dev_v2 = v2_loader.read_dev()
                print_dataset_stats(dev_v2, "Dev")
                test_v2 = v2_loader.read_test()
                print_dataset_stats(test_v2, "Test")
            except FileNotFoundError as e:
                print(
                    f"OpenPI v2 files not found: {e}",
                    file=sys.stderr,
                )

        print(
            f"\nNote: The generation pipeline uses "
            f"filtered train data."
        )
        print(
            f"Filtered criteria: "
            f"'Food and Entertaining, concrete goals only'"
        )
