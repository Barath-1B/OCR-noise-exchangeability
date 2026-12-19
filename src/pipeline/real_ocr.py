"""Real image-to-text OCR and evaluation utilities.

The original :mod:`stage1_ocr` module models an already-corrupted text stream.  This
module is deliberately separate: every transcription here is produced from image
pixels by an OCR engine.
"""

from __future__ import annotations

import hashlib
import re
import subprocess
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
from Levenshtein import distance as levenshtein_distance
from PIL import Image
from scipy.ndimage import uniform_filter


def normalize_text(text: str) -> str:
    """Apply one deterministic normalization before CER and WER evaluation."""

    text = unicodedata.normalize("NFKC", text).casefold()
    text = text.replace("\u2018", "'").replace("\u2019", "'")
    text = re.sub(r"[^\w]+", " ", text, flags=re.UNICODE)
    return re.sub(r"\s+", " ", text).strip()


@dataclass(frozen=True)
class ErrorCounts:
    """Edit counts and denominators for a single document."""

    character_edits: int
    reference_characters: int
    word_edits: int
    reference_words: int

    @property
    def cer(self) -> float:
        return self.character_edits / self.reference_characters if self.reference_characters else 0.0

    @property
    def wer(self) -> float:
        return self.word_edits / self.reference_words if self.reference_words else 0.0


def error_counts(reference: str, hypothesis: str) -> ErrorCounts:
    """Compute unclamped Levenshtein CER/WER after :func:`normalize_text`."""

    normalized_reference = normalize_text(reference)
    normalized_hypothesis = normalize_text(hypothesis)
    reference_words = normalized_reference.split()
    hypothesis_words = normalized_hypothesis.split()
    return ErrorCounts(
        character_edits=levenshtein_distance(normalized_reference, normalized_hypothesis),
        reference_characters=len(normalized_reference),
        word_edits=levenshtein_distance(reference_words, hypothesis_words),
        reference_words=len(reference_words),
    )


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _otsu_threshold(gray: np.ndarray) -> int:
    histogram = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
    total = gray.size
    probabilities = histogram / total
    cumulative_probability = np.cumsum(probabilities)
    cumulative_mean = np.cumsum(probabilities * np.arange(256))
    total_mean = cumulative_mean[-1]
    denominator = cumulative_probability * (1.0 - cumulative_probability)
    between_class = np.zeros(256, dtype=np.float64)
    valid = denominator > 0
    between_class[valid] = (
        total_mean * cumulative_probability[valid] - cumulative_mean[valid]
    ) ** 2 / denominator[valid]
    return int(np.argmax(between_class))


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    padded = np.pad(mask.astype(np.int8), (1, 1))
    transitions = np.diff(padded)
    starts = np.flatnonzero(transitions == 1)
    ends = np.flatnonzero(transitions == -1)
    return list(zip(starts.tolist(), ends.tolist()))


def segment_handwritten_lines(
    image: Image.Image,
    *,
    minimum_height_fraction: float = 0.004,
    maximum_gap_fraction: float = 0.006,
) -> list[Image.Image]:
    """Segment a handwritten page into line crops using its ink projection.

    Long ruling lines are removed from the segmentation mask.  The returned crops
    retain the original RGB pixels and include proportional padding.
    """

    rgb = image.convert("RGB")
    original_width, original_height = rgb.size
    analysis = rgb.copy()
    analysis.thumbnail((1800, 1800))
    gray = np.asarray(analysis.convert("L"), dtype=np.float32)
    height, width = gray.shape

    # Local background subtraction is robust to shadows, blue paper, and folds.
    window = max(25, int(round(min(height, width) * 0.03)))
    local_background = uniform_filter(gray, size=window, mode="reflect")
    darkness = local_background - gray
    ink = darkness > 12.0

    # Ruling lines and scanner borders otherwise connect unrelated text rows.
    row_density = ink.mean(axis=1)
    column_density = ink.mean(axis=0)
    ink[row_density >= 0.80, :] = False
    ink[:, column_density >= 0.65] = False

    signal = np.maximum(darkness - 12.0, 0.0)
    signal[~ink] = 0.0
    row_signal = signal.sum(axis=1)
    usable_rows = row_density < 0.80
    signal_threshold = max(
        width * 0.5,
        float(np.quantile(row_signal[usable_rows], 0.75)),
    )
    active_rows = row_signal > signal_threshold
    bridge = max(1, int(round(height * maximum_gap_fraction)))
    if bridge > 1:
        active_rows = np.convolve(
            active_rows.astype(np.int16), np.ones(bridge, dtype=np.int16), mode="same"
        ) > 0

    minimum_height = max(3, int(round(height * minimum_height_fraction)))
    crops: list[Image.Image] = []
    for start, end in _runs(active_rows):
        if end - start < minimum_height:
            continue
        line_ink = ink[start:end]
        column_support = line_ink.sum(axis=0)
        active_columns = np.flatnonzero(
            column_support >= max(1, int(round((end - start) * 0.10)))
        )
        if not len(active_columns):
            continue
        line_height = end - start
        padding_y = max(3, int(round(line_height * 0.25)))
        padding_x = max(5, int(round(line_height * 0.40)))
        x0 = max(0, int(active_columns[0]) - padding_x)
        x1 = min(width, int(active_columns[-1]) + 1 + padding_x)
        y0 = max(0, start - padding_y)
        y1 = min(height, end + padding_y)
        if x1 - x0 >= 8 and y1 - y0 >= 8:
            scale_x = original_width / width
            scale_y = original_height / height
            crops.append(
                rgb.crop(
                    (
                        round(x0 * scale_x),
                        round(y0 * scale_y),
                        round(x1 * scale_x),
                        round(y1 * scale_y),
                    )
                )
            )
    return crops


def count_truncated(generated, eos_token_id: int | None) -> int:
    """Number of decodes in a batch that ended without emitting EOS.

    Column 0 is excluded deliberately. TrOCR checkpoints commonly set
    ``decoder_start_token_id == eos_token_id`` (both are 2 for
    trocr-large-handwritten), so every sequence OPENS with the EOS id. A naive
    ``(generated == eos).any(dim=1)`` is then true by construction and the
    truncation count is forced to zero regardless of what the decoder did --
    a forced-value metric of exactly the kind this project's degeneracy battery
    exists to catch. Truncation must therefore be judged on the generated body.
    """
    if eos_token_id is None:
        return 0
    body = generated[:, 1:]
    if body.shape[1] == 0:
        return int(generated.shape[0])
    return int((~(body == eos_token_id).any(dim=1)).sum().item())


class TrOCREngine:
    """Batched TrOCR inference over explicit line crops."""

    def __init__(
        self,
        model_name_or_path: str | Path,
        *,
        batch_size: int = 8,
        local_files_only: bool = True,
        max_new_tokens: int | None = None,
    ) -> None:
        from transformers import TrOCRProcessor, VisionEncoderDecoderModel

        model_source = str(model_name_or_path)
        self.processor = TrOCRProcessor.from_pretrained(
            model_source, local_files_only=local_files_only
        )
        self.model = VisionEncoderDecoderModel.from_pretrained(
            model_source, local_files_only=local_files_only
        )
        self.model.eval()
        self.batch_size = batch_size
        self.model_source = model_source
        # This checkpoint's generation_config.json sets no max_length, so the
        # transformers default of 20 tokens applies per line crop. That is a
        # length ceiling on every prediction, and a ceiling that binds often
        # would mean part of the reported error is truncation rather than
        # misrecognition. Counted rather than argued about: a decode that ends
        # without an EOS token was cut off.
        self.lines_decoded = 0
        self.lines_truncated = 0
        # None keeps the checkpoint default (20 tokens). Raising it is not free:
        # a decode that has already failed will keep going, and TrOCR's failure
        # mode is repetition, so a longer budget can turn a short wrong line into
        # a long wrong one. Which effect dominates is an empirical question, which
        # is why this is a flag with both settings measured rather than a constant.
        self.max_new_tokens = max_new_tokens

    @property
    def truncation_rate(self) -> float:
        """Share of line decodes that ended at the length cap instead of an EOS."""
        return self.lines_truncated / self.lines_decoded if self.lines_decoded else 0.0

    def transcribe_lines(self, lines: Sequence[Image.Image]) -> list[str]:
        import torch

        eos_token_id = self.model.generation_config.eos_token_id
        predictions: list[str] = []
        for offset in range(0, len(lines), self.batch_size):
            batch = [image.convert("RGB") for image in lines[offset : offset + self.batch_size]]
            pixel_values = self.processor(images=batch, return_tensors="pt").pixel_values
            with torch.inference_mode():
                # Use the checkpoint's generation configuration.  In particular,
                # do not lengthen failed decodes and turn them into repeated text.
                if self.max_new_tokens is None:
                    generated = self.model.generate(pixel_values)
                else:
                    generated = self.model.generate(
                        pixel_values, max_new_tokens=self.max_new_tokens
                    )
            self.lines_decoded += generated.shape[0]
            if eos_token_id is not None:
                self.lines_truncated += count_truncated(generated, eos_token_id)
            decoded = self.processor.batch_decode(
                generated,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=True,
            )
            predictions.extend(text.strip() for text in decoded)
        return predictions

    def transcribe_pages(self, image_paths: Iterable[Path]) -> tuple[str, int]:
        all_lines: list[Image.Image] = []
        page_line_counts: list[int] = []
        for image_path in image_paths:
            with Image.open(image_path) as image:
                lines = segment_handwritten_lines(image)
            if not lines:
                raise RuntimeError(f"No text lines detected in {image_path}")
            all_lines.extend(lines)
            page_line_counts.append(len(lines))

        predictions = self.transcribe_lines(all_lines)
        pages: list[str] = []
        cursor = 0
        for count in page_line_counts:
            page_predictions = [text for text in predictions[cursor : cursor + count] if text]
            pages.append("\n".join(page_predictions))
            cursor += count
        return "\n\n".join(pages), len(all_lines)

    def transcribe_path(self, image_path: Path) -> str:
        text, _ = self.transcribe_pages([image_path])
        return text


class TesseractEngine:
    """Tesseract OCR invoked directly, with no implicit fallback."""

    def __init__(self, executable: str | Path, *, language: str = "eng", psm: int = 6) -> None:
        self.executable = str(executable)
        self.language = language
        self.psm = psm

    def version(self) -> str:
        completed = subprocess.run(
            [self.executable, "--version"], check=True, capture_output=True, text=True
        )
        return completed.stdout.splitlines()[0].strip()

    def transcribe_bytes(self, image_bytes: bytes) -> str:
        completed = subprocess.run(
            [
                self.executable,
                "stdin",
                "stdout",
                "-l",
                self.language,
                "--psm",
                str(self.psm),
            ],
            input=image_bytes,
            check=True,
            capture_output=True,
        )
        return completed.stdout.decode("utf-8", errors="replace").strip()

    def transcribe_path(self, image_path: Path) -> str:
        return self.transcribe_bytes(image_path.read_bytes())
