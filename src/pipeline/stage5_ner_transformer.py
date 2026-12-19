"""
Transformer-based Named Entity Recognition stage (Phase-B real-model replacement
for the dictionary NER in stage5_ner.py).

Design principle: the *evaluation metric is held constant* — this stage computes
exactly the same entity-text set-based precision/recall/F1 (plus punctuation-
normalized variants) as `NERStage`, reusing its static helpers. The ONLY changed
variable versus the dictionary baseline is the entity *extractor*: a real
Hugging Face token-classification model instead of a SNOMED-dictionary lookup.
This makes the re-run a clean single-variable test of whether the paper's
findings survive a real NER model.

The model id is configurable (any HF token-classification checkpoint), so running
a second model — e.g. a scispaCy/BC5CDR-style drug/disease model exported to HF
format — is a config switch, not a code change.

Output dict contract matches NERStage.process() exactly (keys: entities, f1,
precision, recall, norm_f1, norm_precision, norm_recall, stage_metrics), plus two
additive, harmless keys (entity_types, model_name) for downstream analysis.
"""

from functools import lru_cache

from .stage5_ner import NERStage, compute_span_type_metrics, compute_type_metrics


@lru_cache(maxsize=4)
def _load_pipeline(model_name: str, revision: str | None = None, device: int = -1):
    """Load and cache a HF token-classification pipeline (once per model id).

    aggregation_strategy='simple' merges sub-word tokens into whole-entity spans
    with clean surface text (no '##' artifacts). device=-1 forces CPU, which
    keeps inference deterministic and matches the pinned CPU-only torch build.
    """
    from transformers import (
        AutoModelForTokenClassification,
        AutoTokenizer,
        pipeline,
    )

    tokenizer = AutoTokenizer.from_pretrained(model_name, revision=revision, local_files_only=True)
    model = AutoModelForTokenClassification.from_pretrained(model_name, revision=revision, local_files_only=True)
    model.eval()
    return pipeline(
        task="ner",
        model=model,
        tokenizer=tokenizer,
        aggregation_strategy="simple",
        device=device,
    )


class TransformerNERStage:
    """Real transformer NER stage; metric-compatible with NERStage."""

    # A BERT encoder accepts 512 positions. The HF token-classification pipeline
    # truncates a longer document silently: it returns entities for the first 512
    # tokens and nothing after, with no error and no warning in the returned value.
    # Measured on this project's corpora, that discarded the tail of 8% of
    # handwritten and 18-25% of ClinOCR documents -- and asymmetrically, because
    # insertion-heavy OCR hypotheses overflow more often than their references, so
    # the loss did not cancel between the two sides of a comparison.
    #
    # Windows are expressed in tokens and cut on token boundaries, then mapped back
    # to character offsets, so a window never splits a word.
    _MAX_WINDOW_TOKENS = 510  # 512 minus [CLS] and [SEP]
    _WINDOW_OVERLAP_TOKENS = 128

    def __init__(self, model_name: str = "d4data/biomedical-ner-all", revision: str | None = None, device: int = -1):
        self.model_name = model_name
        self.device = device
        self.revision = revision
        # Eagerly load so a bad model id / offline failure surfaces at
        # construction time (in ExperimentRunner.__init__), not mid-matrix.
        self._ner = _load_pipeline(model_name, revision, device)
        # Counted so a run can report how much of its corpus needed windowing
        # rather than leaving it to be inferred.
        self.documents_windowed = 0
        self.windows_run = 0

    def _windows(self, text: str) -> list[tuple[int, int]]:
        """Character (start, end) spans covering the text in overlapping token windows.

        Returns a single full-text span when the document fits, so short documents
        take exactly the path they took before windowing existed.
        """
        tokenizer = self._ner.tokenizer
        encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        offsets = [span for span in encoded["offset_mapping"] if span[1] > span[0]]
        if len(offsets) <= self._MAX_WINDOW_TOKENS:
            return [(0, len(text))]

        stride = self._MAX_WINDOW_TOKENS - self._WINDOW_OVERLAP_TOKENS
        windows: list[tuple[int, int]] = []
        start_token = 0
        while start_token < len(offsets):
            end_token = min(start_token + self._MAX_WINDOW_TOKENS, len(offsets))
            windows.append((offsets[start_token][0], offsets[end_token - 1][1]))
            if end_token == len(offsets):
                break
            start_token += stride
        return windows

    def process(self, text: str, ground_truth_entities: list) -> dict:
        extracted = self._extract_entities(text)

        # Identical metric computation to the dictionary baseline.
        precision, recall, f1 = NERStage._compute_metrics(extracted, ground_truth_entities)
        norm_precision, norm_recall, norm_f1 = NERStage._compute_normalized_metrics(
            extracted, ground_truth_entities
        )
        type_precision, type_recall, type_f1 = compute_type_metrics(
            extracted, ground_truth_entities
        )
        span_type_precision, span_type_recall, span_type_f1 = compute_span_type_metrics(
            extracted, ground_truth_entities
        )

        return {
            "entities": extracted,
            "f1": f1,
            "precision": precision,
            "recall": recall,
            "norm_f1": norm_f1,
            "norm_precision": norm_precision,
            "norm_recall": norm_recall,
            "type_f1": type_f1,
            "type_precision": type_precision,
            "type_recall": type_recall,
            "span_type_f1": span_type_f1,
            "span_type_precision": span_type_precision,
            "span_type_recall": span_type_recall,
            "entity_types": sorted({e["label"] for e in extracted}),
            "model_name": self.model_name,
            "stage_metrics": {
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "norm_precision": norm_precision,
                "norm_recall": norm_recall,
                "norm_f1": norm_f1,
                "type_precision": type_precision,
                "type_recall": type_recall,
                "type_f1": type_f1,
                "span_type_precision": span_type_precision,
                "span_type_recall": span_type_recall,
                "span_type_f1": span_type_f1,
            },
        }

    # Merge two spans of the same entity type when the gap between them is only
    # whitespace/punctuation of at most this many characters. This repairs the
    # sub-word over-splitting some token-classification models emit even under
    # aggregation_strategy='simple' (e.g. lisinopril → li / ##sin / ##opril).
    _MERGE_GAP = 1

    def _extract_entities(self, text: str) -> list:
        """Run the transformer, merge over-split sub-word spans by character
        offset, and take surface text from the ORIGINAL string (no '##'
        artifacts). Output matches NERStage's entity-dict shape."""
        if not text or not text.strip():
            return []

        windows = self._windows(text)
        if len(windows) > 1:
            self.documents_windowed += 1
        self.windows_run += len(windows)

        # Collect spans from every window in DOCUMENT coordinates. A window's
        # pipeline call reports offsets relative to the slice it was given, so the
        # slice's own start is added back.
        # Keyed by document-level span, not by (span, label). Overlapping windows
        # re-detect the same entity, and the two detections do not always agree on
        # type -- the same characters read as one label with the left context and
        # another with the right. Keying on the span alone keeps one entity per
        # stretch of text and resolves the disagreement by confidence; keying on
        # (span, label) would emit both and double-count the mention.
        #
        # ponytail: exact-span collisions only. Partially overlapping spans with
        # different labels survive as separate entities; the same-label case is
        # already merged below. Tighten to interval-overlap resolution if a corpus
        # shows it mattering.
        best: dict[tuple[int, int], dict] = {}
        for window_start, window_end in windows:
            chunk = text[window_start:window_end]
            for span in self._ner(chunk):
                if span.get("start") is None or span.get("end") is None:
                    continue
                start = int(span["start"]) + window_start
                end = int(span["end"]) + window_start
                shifted = {**span, "start": start, "end": end}
                previous = best.get((start, end))
                if previous is None or float(shifted.get("score", 0.0)) > float(previous.get("score", 0.0)):
                    best[(start, end)] = shifted

        raw = sorted(best.values(), key=lambda s: (int(s["start"]), int(s["end"])))

        merged: list[dict] = []
        for span in raw:
            start, end = int(span["start"]), int(span["end"])
            label = str(span.get("entity_group", "ENTITY"))
            score = float(span.get("score", 0.0))
            if merged:
                prev = merged[-1]
                gap_text = text[prev["end"]:start]
                # Merge if same type and the intervening text is short and
                # non-alphanumeric (sub-word continuation or a single separator).
                if (
                    label == prev["label"]
                    and start - prev["end"] <= self._MERGE_GAP
                    and not any(c.isalnum() for c in gap_text)
                ):
                    prev["end"] = max(prev["end"], end)
                    prev["score"] = min(prev["score"], score)
                    continue
            merged.append({"label": label, "start": start, "end": end, "score": score})

        entities = []
        for m in merged:
            surface = text[m["start"]:m["end"]].strip()
            if not surface:
                continue
            entities.append({
                "text": surface,
                "label": m["label"],
                "start": m["start"],
                "end": m["end"],
                "score": m["score"],
            })
        entities.sort(key=lambda d: d["start"])
        return entities
