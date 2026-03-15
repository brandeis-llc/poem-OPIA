"""
Standalone training script for the Pointwise Mutual Information (PMI) model.
"""

import argparse
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

# Add project root to path to allow direct execution
project_root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(project_root))

from trigger_detection.prediction.pmi.model_wrapper import PMIModel

def main():
    """Main entry point for PMI model training."""
    parser = argparse.ArgumentParser(
        description="Train a Pointwise Mutual Information (PMI) model from a text corpus.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument("--corpus-paths", type=str, nargs="+", required=True, help="Paths to corpus text files or a single zip file containing .txt files.")
    parser.add_argument("--output-path", type=str, required=True, help="Path to save the trained model file (e.g., models/pmi.json).")
    parser.add_argument("--context-window", type=int, default=5, help="Context window size for co-occurrence counting.")
    parser.add_argument("--min-frequency", type=int, default=5, help="Minimum frequency for a lemma to be included in the vocabulary.")
    parser.add_argument("--min-token-length", type=int, default=2, help="Minimum length for a token to be considered.")

    args = parser.parse_args()

    corpus_paths = []
    temp_dir = None
    try:
        if len(args.corpus_paths) == 1 and args.corpus_paths[0].endswith(".zip"):
            zip_path = Path(args.corpus_paths[0])
            if not zip_path.exists():
                raise FileNotFoundError(f"Zip file not found: {zip_path}")
            temp_dir = tempfile.mkdtemp(prefix="pmi_corpus_")
            print(f"Extracting zip file to temporary directory: {temp_dir}")
            with zipfile.ZipFile(zip_path, "r") as zip_ref:
                txt_files = [name for name in zip_ref.namelist() if name.endswith(".txt") and not name.startswith('__MACOSX')]
                if not txt_files:
                    raise ValueError(f"No .txt files found in zip: {zip_path}")
                for txt_file in txt_files:
                    zip_ref.extract(txt_file, temp_dir)
                    corpus_paths.append(Path(temp_dir) / txt_file)
            print(f"Extracted {len(corpus_paths)} .txt files from zip.")
        else:
            corpus_paths = [Path(p) for p in args.corpus_paths]
            for p in corpus_paths:
                if not p.exists():
                    raise FileNotFoundError(f"Corpus file not found: {p}")

        output_path = Path(args.output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        print("\nTraining PMI model with:")
        print(f"  Corpus files: {len(corpus_paths)} files")
        print(f"  Context window: {args.context_window}")
        print(f"  Minimum frequency: {args.min_frequency}")
        print(f"  Minimum token length: {args.min_token_length}")
        print(f"  Output path: {output_path}")

        model = PMIModel()
        model.train(
            corpus_paths=corpus_paths,
            context_window=args.context_window,
            min_frequency=args.min_frequency,
            min_token_length=args.min_token_length,
            model_save_path=output_path
        )
        print(f"\n✅ Training completed successfully! Model saved to {output_path}")

    except (FileNotFoundError, ValueError) as e:
        print(f"❌ Error: {e}", file=sys.stderr)
        sys.exit(1)
    finally:
        if temp_dir:
            print(f"Cleaning up temporary directory: {temp_dir}")
            shutil.rmtree(temp_dir)

if __name__ == "__main__":
    main()