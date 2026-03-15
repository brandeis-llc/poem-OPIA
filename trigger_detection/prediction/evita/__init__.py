"""
EVITA baseline model for trigger detection using TTK.
"""

import sys
import os
import subprocess
import tempfile
from pathlib import Path
from typing import List, Dict, Optional
import xml.etree.ElementTree as ET
import re

from .. import PredictionModel, Span


class Predictor(PredictionModel):
    """
    EVITA baseline model wrapper using TTK (Tarsqi Toolkit).

    EVITA is a rule-based event extraction system that identifies events
    and their attributes in text using TimeML annotation standards.
    """

    def __init__(self, ttk_path: Optional[Path] = None):
        """
        Initialize EVITA model.

        Args:
            ttk_path: Path to TTK installation directory
        """
        super().__init__("EVITA")

        # Set TTK path
        if ttk_path is None:
            self.ttk_path = Path(__file__).parent.parent.parent.parent / "lib" / "ttk"
        else:
            self.ttk_path = Path(ttk_path)

        if not self.ttk_path.exists():
            raise FileNotFoundError(f"TTK not found at {self.ttk_path}")

        # Path to tarsqi.py script
        self.tarsqi_script = self.ttk_path / "tarsqi.py"
        if not self.tarsqi_script.exists():
            raise FileNotFoundError(f"tarsqi.py not found at {self.tarsqi_script}")

        # Path to config file
        self.config_file = self.ttk_path / "config.txt"
        if not self.config_file.exists():
            raise FileNotFoundError(f"config.txt not found at {self.config_file}")

    def predict(self, sentence: str, openpi_metadata: Dict = None) -> List[Span]:
        """
        Predict trigger spans using EVITA.

        Args:
            sentence: Input sentence
            openpi_metadata: Optional metadata (not used by EVITA)

        Returns:
            List of predicted spans with confidence scores
        """
        try:
            # Create temporary input file with plain text
            with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False) as input_file:
                input_file.write(sentence)
                input_file_path = input_file.name

            # Create temporary output file path (don't create the file yet)
            output_file_fd, output_file_path = tempfile.mkstemp(suffix='.xml')
            os.close(output_file_fd)  # Close the file descriptor
            os.unlink(output_file_path)  # Remove the file so TTK can create it

            try:
                # Run TTK with EVITA pipeline on plain text
                cmd = [
                    sys.executable,
                    str(self.tarsqi_script),
                    '--pipeline', 'PREPROCESSOR,EVITA',
                    '--source', 'text',
                    input_file_path,
                    output_file_path
                ]

                # Set working directory to TTK directory
                result = subprocess.run(
                    cmd,
                    cwd=str(self.ttk_path),
                    capture_output=True,
                    text=True,
                    timeout=30
                )

                if result.returncode != 0:
                    print(f"TTK command failed with return code {result.returncode}")
                    print(f"STDERR: {result.stderr}")
                    print(f"STDOUT: {result.stdout}")
                    return []

                # Parse output XML to extract EVENT tags
                spans = self._extract_events_from_xml(output_file_path, sentence)
                return spans

            finally:
                # Clean up temporary files
                try:
                    os.unlink(input_file_path)
                    os.unlink(output_file_path)
                except OSError:
                    pass

        except Exception as e:
            print(f"Error in EVITA prediction: {e}")
            return []

    def predict_batch(self, sentences: List[str], openpi_metadata_list: List[Dict] = None) -> List[List[Span]]:
        """
        Predict trigger spans for multiple sentences efficiently.
        Processes sentences in smaller batches to reduce subprocess overhead.

        Args:
            sentences: List of input sentences
            openpi_metadata_list: Optional list of metadata dicts (not used by EVITA)

        Returns:
            List of predictions for each sentence
        """
        if not sentences:
            return []

        # Process in batches of 50 to balance speed vs memory
        batch_size = 50
        all_results = []

        for i in range(0, len(sentences), batch_size):
            batch = sentences[i:i + batch_size]
            print(f"Processing batch {i//batch_size + 1}/{(len(sentences) + batch_size - 1)//batch_size} ({len(batch)} sentences)")

            batch_results = self._process_batch(batch)
            all_results.extend(batch_results)

        return all_results

    def _process_batch(self, sentences: List[str]) -> List[List[Span]]:
        """Process a batch of sentences through TTK."""
        try:
            # Create temporary input file with all sentences
            with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False) as input_file:
                # Write all sentences separated by double newlines
                content = '\n\n'.join(sentences)
                input_file.write(content)
                input_file_path = input_file.name

            # Create temporary output file path
            output_file_fd, output_file_path = tempfile.mkstemp(suffix='.xml')
            os.close(output_file_fd)
            os.unlink(output_file_path)

            try:
                # Run TTK with EVITA pipeline
                cmd = [
                    sys.executable,
                    str(self.tarsqi_script),
                    '--pipeline', 'PREPROCESSOR,EVITA',
                    '--source', 'text',
                    input_file_path,
                    output_file_path
                ]

                result = subprocess.run(
                    cmd,
                    cwd=str(self.ttk_path),
                    capture_output=True,
                    text=True,
                    timeout=120
                )

                if result.returncode != 0:
                    print(f"TTK batch command failed: {result.stderr}")
                    # Fallback to individual predictions
                    return [self.predict(sentence) for sentence in sentences]

                # Parse output and separate by original sentences
                return self._extract_batch_events_from_xml(output_file_path, sentences)

            finally:
                try:
                    os.unlink(input_file_path)
                    os.unlink(output_file_path)
                except OSError:
                    pass

        except Exception as e:
            print(f"Error in batch processing: {e}")
            # Fallback to individual predictions
            return [self.predict(sentence) for sentence in sentences]

    def _extract_batch_events_from_xml(self, xml_file_path: str, original_sentences: List[str]) -> List[List[Span]]:
        """Extract events from batch TTK output and map to original sentences."""
        try:
            with open(xml_file_path, 'r', encoding='utf-8') as f:
                content = f.read()

            root = ET.fromstring(content)

            # Get the full processed text
            text_elem = root.find('.//text')
            if text_elem is None:
                return [[] for _ in original_sentences]

            full_text = text_elem.text or ''

            # Find all EVENT elements
            events = root.findall('.//EVENT')

            # Calculate sentence boundaries in the full text
            sentence_boundaries = []
            current_pos = 0
            for sentence in original_sentences:
                start_pos = full_text.find(sentence, current_pos)
                if start_pos == -1:
                    # Fallback: approximate position
                    start_pos = current_pos
                    end_pos = start_pos + len(sentence)
                else:
                    end_pos = start_pos + len(sentence)

                sentence_boundaries.append((start_pos, end_pos))
                current_pos = end_pos

            # Group events by sentence
            results = [[] for _ in original_sentences]

            for event in events:
                begin_attr = event.get('begin')
                end_attr = event.get('end')

                if begin_attr is not None and end_attr is not None:
                    try:
                        event_start = int(begin_attr)
                        event_end = int(end_attr)

                        # Find which sentence this event belongs to
                        for i, (sent_start, sent_end) in enumerate(sentence_boundaries):
                            if sent_start <= event_start < sent_end:
                                # Adjust positions relative to sentence start
                                relative_start = event_start - sent_start
                                relative_end = event_end - sent_start

                                # Validate bounds
                                if 0 <= relative_start < len(original_sentences[i]) and 0 < relative_end <= len(original_sentences[i]):
                                    event_text = original_sentences[i][relative_start:relative_end]
                                    span = Span(
                                        start=relative_start,
                                        end=relative_end,
                                        text=event_text,
                                        confidence=0.8
                                    )
                                    results[i].append(span)
                                break

                    except (ValueError, IndexError):
                        continue

            return results

        except Exception as e:
            print(f"Error extracting batch events: {e}")
            return [[] for _ in original_sentences]

    def _extract_events_from_xml(self, xml_file_path: str, original_sentence: str) -> List[Span]:
        """
        Extract EVENT tags from TTK output XML and convert to spans.

        Args:
            xml_file_path: Path to TTK output XML file
            original_sentence: Original input sentence for span alignment

        Returns:
            List of spans corresponding to detected events
        """
        spans = []

        try:
            # Read the XML file
            with open(xml_file_path, 'r', encoding='utf-8') as f:
                content = f.read()

            # Parse XML
            root = ET.fromstring(content)

            # Find all EVENT elements in tarsqi_tags
            events = root.findall('.//EVENT')

            for event in events:
                # Get begin and end attributes for exact positioning
                begin_attr = event.get('begin')
                end_attr = event.get('end')

                if begin_attr is not None and end_attr is not None:
                    try:
                        begin_pos = int(begin_attr)
                        end_pos = int(end_attr)

                        # Extract text from original sentence
                        event_text = original_sentence[begin_pos:end_pos]

                        # Create span with exact positions from TTK
                        span = Span(
                            start=begin_pos,
                            end=end_pos,
                            text=event_text,
                            confidence=0.8  # EVITA is rule-based, assign moderate confidence
                        )
                        spans.append(span)

                    except (ValueError, IndexError) as e:
                        print(f"Error parsing EVENT positions: {e}")
                        continue

            return spans

        except Exception as e:
            print(f"Error parsing XML output: {e}")
            return []

    @staticmethod
    def prep_argparser(parser: "argparse.ArgumentParser") -> None:
        """Add model-specific arguments to the argument parser."""
        parser.add_argument('--ttk-path', type=str, help="Custom path to TTK installation directory.")
        parser.add_argument('--batch-size', type=int, default=50, help="Batch size for EVITA processing.")

    @staticmethod
    def from_args(args: "argparse.Namespace") -> "Predictor":
        """Create a model instance from parsed command-line arguments."""
        print("Initializing EVITA model...")
        return Predictor(ttk_path=args.ttk_path)