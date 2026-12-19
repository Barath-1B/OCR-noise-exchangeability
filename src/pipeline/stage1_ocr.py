import jiwer
from pathlib import Path
from typing import Protocol

from .real_ocr import error_counts


class ImageOCREngine(Protocol):
    def transcribe_path(self, image_path: Path) -> str: ...


class OCRStage:
    """
    Stage 1 interface for simulated text corruption and real image OCR.

    ``process`` preserves the historical text-only experiment. ``process_image``
    invokes an explicit OCR engine on image pixels.
    """

    def process(self, text: str, ground_truth: str) -> dict:
        """
        Process text through OCR stage.

        Args:
            text: Pre-injected OCR output (already contains errors from injection)
            ground_truth: Original ground truth text

        Returns:
            Dict with keys: output_text, cer, wer, stage_metrics
        """
        # In simulation, OCR output is the input (already injected)
        output_text = text

        # Compute Character Error Rate (CER)
        cer = self._compute_cer(text, ground_truth)

        # Compute Word Error Rate (WER)
        wer = self._compute_wer(text, ground_truth)

        return {
            'output_text': output_text,
            'cer': cer,
            'wer': wer,
            'stage_metrics': {
                'cer': cer,
                'wer': wer
            }
        }

    def process_image(
        self,
        image_path: str | Path,
        ground_truth: str,
        engine: ImageOCREngine,
    ) -> dict:
        """Transcribe one image and score its output without clamping error rates."""

        path = Path(image_path)
        if not path.is_file():
            raise FileNotFoundError(path)
        output_text = engine.transcribe_path(path)
        counts = error_counts(ground_truth, output_text)
        return {
            "output_text": output_text,
            "cer": counts.cer,
            "wer": counts.wer,
            "input_mode": "image",
            "engine": type(engine).__name__,
            "stage_metrics": {"cer": counts.cer, "wer": counts.wer},
        }

    @staticmethod
    def _compute_cer(text: str, ground_truth: str) -> float:
        """
        Compute Character Error Rate.
        CER = edit_distance(chars) / len(ground_truth_chars)
        """
        if len(ground_truth) == 0:
            return 0.0
        # Use jiwer at character level by joining individual characters as "words"
        gt_chars = ' '.join(list(ground_truth))
        hyp_chars = ' '.join(list(text)) if text else ''
        cer = jiwer.wer(gt_chars, hyp_chars)
        return min(1.0, max(0.0, cer))

    @staticmethod
    def _compute_wer(text: str, ground_truth: str) -> float:
        """
        Compute Word Error Rate using jiwer (proper word-level edit distance).
        WER = (substitutions + deletions + insertions) / num_words(ground_truth)
        Result is clamped to [0.0, 1.0].
        """
        gt_words = ground_truth.split()
        if len(gt_words) == 0:
            return 0.0
        if not text.strip():
            return 1.0
        wer = jiwer.wer(ground_truth, text)
        return min(1.0, max(0.0, wer))
