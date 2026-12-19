"""Long-document windowing for the transformer NER stage.

A BERT encoder accepts 512 positions and the HF token-classification pipeline
truncates a longer document *silently* -- entities for the first 512 tokens, then
nothing, with no error. Measured on this project's corpora that discarded the
tail of 8% of handwritten and 18-25% of ClinOCR documents, and asymmetrically,
because insertion-heavy OCR hypotheses overflow more often than their references.

These tests pin the windowing that fixes it. They use a stub pipeline rather than
the real model so they assert the windowing arithmetic -- offset reconstruction,
overlap deduplication, boundary entities -- rather than a checkpoint's opinions,
and so they run without a model download.
"""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.pipeline.stage5_ner_transformer import TransformerNERStage


class StubTokenizer:
    """Whitespace tokenizer with the offset-mapping contract the stage relies on."""

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        offsets = []
        position = 0
        for word in text.split(" "):
            if word:
                offsets.append((position, position + len(word)))
            position += len(word) + 1
        return {"offset_mapping": offsets, "input_ids": list(range(len(offsets)))}


class StubPipeline:
    """Tags every occurrence of a marker word, reporting slice-relative offsets.

    Slice-relative is the whole point: the real pipeline reports offsets into the
    string it was handed, so a windowed call must add the window's start back.
    """

    def __init__(self, marker="DRUG", label="Medication"):
        self.tokenizer = StubTokenizer()
        self.marker = marker
        self.label = label
        self.calls = []

    def __call__(self, text):
        self.calls.append(text)
        spans = []
        start = text.find(self.marker)
        while start != -1:
            spans.append({
                "start": start,
                "end": start + len(self.marker),
                "entity_group": self.label,
                "score": 0.99,
            })
            start = text.find(self.marker, start + 1)
        return spans


def make_stage(pipeline, max_window=10, overlap=4):
    stage = TransformerNERStage.__new__(TransformerNERStage)
    stage.model_name = "stub"
    stage.device = -1
    stage.revision = None
    stage._ner = pipeline
    stage.documents_windowed = 0
    stage.windows_run = 0
    stage._MAX_WINDOW_TOKENS = max_window
    stage._WINDOW_OVERLAP_TOKENS = overlap
    return stage


def test_short_document_uses_a_single_window():
    """Documents that fit must take exactly the pre-windowing path."""
    stage = make_stage(StubPipeline())
    text = "patient given DRUG today"
    assert stage._windows(text) == [(0, len(text))]
    stage._extract_entities(text)
    assert stage.documents_windowed == 0
    assert stage.windows_run == 1


def test_entity_beyond_the_window_limit_is_recovered():
    """The regression this module exists for: an entity past the token cap.

    Without windowing the stage returned nothing after the cap, silently.
    """
    stage = make_stage(StubPipeline())
    # 40 filler tokens, then the entity: far beyond the 10-token stub window.
    text = " ".join(["filler"] * 40 + ["DRUG"])
    entities = stage._extract_entities(text)
    assert len(entities) == 1
    assert entities[0]["text"] == "DRUG"
    # Offsets must be document-level, not window-level.
    assert entities[0]["start"] == text.index("DRUG")
    assert stage.documents_windowed == 1
    assert stage.windows_run > 1


def test_offsets_are_document_level_across_every_window():
    """Each recovered entity's offsets must index the original document."""
    stage = make_stage(StubPipeline())
    parts = []
    for index in range(6):
        parts += ["filler"] * 8 + ["DRUG"]
    text = " ".join(parts)
    entities = stage._extract_entities(text)
    assert len(entities) == 6
    for entity in entities:
        assert text[entity["start"]:entity["end"]] == "DRUG"


def test_overlap_does_not_double_count():
    """An entity inside the overlap is detected twice and must be reported once."""
    stage = make_stage(StubPipeline(), max_window=10, overlap=6)
    text = " ".join(["filler"] * 7 + ["DRUG"] + ["filler"] * 12)
    windows = stage._windows(text)
    marker = text.index("DRUG")
    covering = [w for w in windows if w[0] <= marker and marker < w[1]]
    assert len(covering) > 1, "test needs the entity to fall inside the overlap"
    entities = stage._extract_entities(text)
    assert len(entities) == 1


def test_windows_cover_the_whole_document_with_overlap():
    stage = make_stage(StubPipeline())
    text = " ".join(["token"] * 45)
    windows = stage._windows(text)
    assert windows[0][0] == 0
    assert windows[-1][1] == len(text)
    for earlier, later in zip(windows, windows[1:]):
        assert later[0] < earlier[1], "consecutive windows must overlap"


def test_conflicting_labels_on_one_span_yield_one_entity():
    """Windowing can read one span two ways; that is one entity, not two.

    Keying deduplication on (span, label) instead of span would emit both and
    double-count the mention in every downstream count.
    """

    class TwoLabelPipeline(StubPipeline):
        def __call__(self, text):
            spans = super().__call__(text)
            # Second window reports the same span under a different type.
            label = "Medication" if len(self.calls) == 1 else "Sign_symptom"
            score = 0.99 if len(self.calls) == 1 else 0.40
            return [{**s, "entity_group": label, "score": score} for s in spans]

    stage = make_stage(TwoLabelPipeline(), max_window=10, overlap=6)
    text = " ".join(["filler"] * 7 + ["DRUG"] + ["filler"] * 12)
    entities = stage._extract_entities(text)
    assert len(entities) == 1
    # Resolved by confidence, so the higher-scoring reading wins.
    assert entities[0]["label"] == "Medication"


def test_empty_text_returns_no_entities():
    stage = make_stage(StubPipeline())
    assert stage._extract_entities("") == []
    assert stage._extract_entities("   ") == []


@pytest.mark.parametrize("filler", [11, 25, 60, 130])
def test_no_entity_is_lost_at_any_document_length(filler):
    """Sweep lengths so a window-boundary off-by-one cannot hide at one size."""
    stage = make_stage(StubPipeline())
    text = " ".join(["filler"] * filler + ["DRUG"] + ["filler"] * filler)
    entities = stage._extract_entities(text)
    assert len(entities) == 1, f"lost the entity at filler={filler}"
