from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from pipeline.real_ocr import error_counts, normalize_text, segment_handwritten_lines
from pipeline.stage1_ocr import OCRStage


def test_normalize_text_is_case_and_punctuation_insensitive() -> None:
    assert normalize_text("BP: 120/80\nmmHg") == "bp 120 80 mmhg"
    assert normalize_text("Caf\u00e9") == normalize_text("Cafe\u0301")


def test_error_rates_are_not_clamped() -> None:
    counts = error_counts("a", "a b c")
    assert counts.wer == 2.0
    assert counts.cer > 1.0


def test_line_segmentation_finds_two_separated_text_bands() -> None:
    image = Image.new("RGB", (500, 300), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle((50, 55, 300, 75), fill="black")
    draw.rectangle((80, 190, 440, 215), fill="black")
    lines = segment_handwritten_lines(image)
    assert len(lines) == 2
    assert all(np.asarray(line).mean() < 255 for line in lines)


def test_stage1_image_path_invokes_engine_and_scores_pixels_path(tmp_path: Path) -> None:
    image_path = tmp_path / "page.png"
    Image.new("RGB", (10, 10), "white").save(image_path)

    class StubImageEngine:
        def __init__(self) -> None:
            self.seen: Path | None = None

        def transcribe_path(self, path: Path) -> str:
            self.seen = path
            return "prescription aspirin"

    engine = StubImageEngine()
    result = OCRStage().process_image(image_path, "Prescription: aspirin", engine)
    assert engine.seen == image_path
    assert result["input_mode"] == "image"
    assert result["cer"] == 0.0
    assert result["wer"] == 0.0


def test_truncation_count_is_not_forced_to_zero_by_the_start_token():
    """TrOCR sets decoder_start_token_id == eos_token_id (both 2).

    Counting EOS anywhere in the sequence is therefore true by construction and
    reports zero truncation whatever the decoder did. This pins the forced-value
    bug: a sequence that opens with the start/EOS id and never emits another one
    was cut off at the length cap and must be counted.
    """
    import torch

    from src.pipeline.real_ocr import count_truncated

    eos = 2
    # Row 0: opens with EOS-as-start, never terminates -> truncated.
    # Row 1: opens with EOS-as-start and terminates properly -> not truncated.
    generated = torch.tensor([[2, 10, 11, 12], [2, 10, 2, 1]])
    assert count_truncated(generated, eos) == 1

    # The naive check this replaces would return 0 for both rows.
    assert int((~(generated == eos).any(dim=1)).sum().item()) == 0


def test_truncation_count_handles_degenerate_shapes():
    import torch

    from src.pipeline.real_ocr import count_truncated

    assert count_truncated(torch.tensor([[2], [2]]), 2) == 2  # start token only
    assert count_truncated(torch.tensor([[2, 5, 2]]), None) == 0  # no eos configured
