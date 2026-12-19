import math
import re

import pandas as pd


# ---------------------------------------------------------------------------
# Coarse-type normalization for the entity-TYPE-level metric (Phase B).
#
# Exact-text F1 asks "did the system recover the exact entity string?" — it
# therefore penalizes an OTE drug→drug swap (losartan ≠ lisinopril). The
# type-level metric instead asks "did the system detect a MEDICATION where the
# ground truth has a drug?", counting medication-type entities positionally-
# agnostically. Under an OTE swap the medication count is unchanged, so type-F1
# is robust to identity corruption but still drops when noise destroys the token
# so badly that no medication is detected. Reporting both metrics is the core
# of the dual-metric analysis.
#
# MEDICATION_LABELS unifies the three label schemes present in this project:
#   - ground truth:        'DRUG'
#   - transformer NER:     'Medication'
#   - dictionary NER:      the SNOMED `class` drug-class values below
# Ground truth annotates only drugs in the clinical domains, so MEDICATION is the
# one coarse type shared across all three; restricting the metric to it avoids
# penalizing a model for tagging (correct) conditions the sparse GT never marked.
# ---------------------------------------------------------------------------
MEDICATION_LABELS = frozenset({
    "DRUG", "drug", "Medication",
    # SNOMED drug-class values from data/snomed_mapping.csv
    "Bronchodilator", "Antidiabetic", "Beta Blocker", "Calcium Channel Blocker",
    "Statin", "Antiplatelet", "Antibiotic", "Antifolate DMARD",
    "Analgesic/Antipyretic", "Macrolide", "3rd-gen Cephalosporin", "ACE Inhibitor",
    "ARB", "Anticoagulant", "PPI", "H2 Blocker", "NSAID",
    "Leukotriene Receptor Antagonist", "Folate Supplement", "SSRI",
    "Vitamin B12 Supplement", "Vitamin B6 Supplement", "Corticosteroid",
    "Antimalarial/DMARD", "Proton Pump Inhibitor", "Antihistamine",
})


def _medication_count(entities: list) -> int:
    """Number of entities whose label denotes a medication (any of the schemes)."""
    return sum(1 for e in entities if str(e.get("label", "")) in MEDICATION_LABELS)


def compute_type_metrics(extracted: list, ground_truth: list) -> tuple:
    """Count-based medication-detection precision/recall/F1.

    Positional-agnostic: TP = min(#predicted medications, #GT medications).
    Returns a NaN triple when the ground truth contains no medication entities
    (e.g. FUNSD form labels), so those documents are skipped in aggregation
    exactly like the exact-text metric's empty-set convention.
    """
    pred = _medication_count(extracted)
    gold = _medication_count(ground_truth)

    if gold == 0:
        return math.nan, math.nan, math.nan

    tp = min(pred, gold)
    precision = tp / pred if pred > 0 else 0.0
    recall = tp / gold
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return precision, recall, f1


def compute_span_type_metrics(extracted: list, ground_truth: list, iou_threshold: float = 0.5) -> tuple:
    """Medication P/R/F1 using one-to-one, type-matched span overlap."""
    gold = [e for e in ground_truth if str(e.get("label", "")) in MEDICATION_LABELS]
    pred = [e for e in extracted if str(e.get("label", "")) in MEDICATION_LABELS]
    if not gold:
        return math.nan, math.nan, math.nan
    matched = set()
    tp = 0
    for p in pred:
        best, best_iou = None, 0.0
        for i, g in enumerate(gold):
            if i in matched:
                continue
            inter = max(0, min(int(p["end"]), int(g["end"])) - max(int(p["start"]), int(g["start"])))
            union = (int(p["end"]) - int(p["start"])) + (int(g["end"]) - int(g["start"])) - inter
            overlap = inter / union if union > 0 else 0.0
            if overlap >= iou_threshold and overlap > best_iou:
                best, best_iou = i, overlap
        if best is not None:
            matched.add(best)
            tp += 1
    precision = tp / len(pred) if pred else 0.0
    recall = tp / len(gold)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


class NERStage:
    """
    Named Entity Recognition (NER) stage in the clinical NLP pipeline.

    Uses dictionary-based NER over the SNOMED vocabulary to extract entities
    from the (possibly perturbed) input text and compares the extracted set
    against the ground-truth entity set.

    This is the stage expected to detect Ontology-Traversal Events (OTEs):
    when a SIBLING_PAIRS swap replaces e.g. "lisinopril" with "losartan",
    the dictionary will find "losartan" (a false positive against ground
    truth) and lose "lisinopril" (a false negative), driving F1 down.
    """

    def __init__(self, snomed_df: pd.DataFrame = None):
        self.snomed_df = snomed_df
        self._term_index: list[tuple[str, str]] = []
        if snomed_df is not None:
            seen = set()
            for _, row in snomed_df.iterrows():
                term = str(row["term"]).strip().lower()
                if not term or len(term) < 3 or term in seen:
                    continue
                seen.add(term)
                label = str(row.get("class", "ENTITY")).strip() or "ENTITY"
                self._term_index.append((term, label))
            # Longest first so multi-word terms win during greedy matching.
            self._term_index.sort(key=lambda t: -len(t[0]))

    def process(self, text: str, ground_truth_entities: list) -> dict:
        """
        Process text through NER stage.

        Args:
            text: Clinical text to extract entities from
            ground_truth_entities: List of dicts with keys: text, label, start, end

        Returns:
            Dict with keys: entities, f1, precision, recall, stage_metrics
        """
        extracted_entities = self._extract_entities(text)

        precision, recall, f1 = self._compute_metrics(extracted_entities, ground_truth_entities)
        norm_precision, norm_recall, norm_f1 = self._compute_normalized_metrics(
            extracted_entities, ground_truth_entities
        )
        type_precision, type_recall, type_f1 = compute_type_metrics(
            extracted_entities, ground_truth_entities
        )
        span_type_precision, span_type_recall, span_type_f1 = compute_span_type_metrics(
            extracted_entities, ground_truth_entities
        )

        return {
            "entities": extracted_entities,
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

    def _extract_entities(self, text: str) -> list:
        """Dictionary-based NER: whole-word, case-insensitive, non-overlapping."""
        if not text or not self._term_index:
            return []

        text_lower = text.lower()
        taken: list[tuple[int, int]] = []
        entities: list[dict] = []

        for term, label in self._term_index:
            pattern = re.compile(
                r"(?<![A-Za-z0-9])" + re.escape(term) + r"(?![A-Za-z0-9])"
            )
            for m in pattern.finditer(text_lower):
                s, e = m.start(), m.end()
                if any(not (e <= a or s >= b) for a, b in taken):
                    continue
                taken.append((s, e))
                entities.append({
                    "text": text[s:e],
                    "label": label,
                    "start": s,
                    "end": e,
                })

        entities.sort(key=lambda d: d["start"])
        return entities

    @staticmethod
    def _compute_metrics(extracted: list, ground_truth: list) -> tuple:
        """
        Entity-level set-based P/R/F1. If both sides are empty, returns NaN
        triple so downstream aggregation can skip these documents instead
        of recording a trivial perfect score.
        """
        extracted_texts = {
            e["text"].lower() for e in extracted
            if str(e.get("label", "")) in MEDICATION_LABELS
        }
        gt_texts = {
            e["text"].lower() for e in ground_truth
            if str(e.get("label", "")) in MEDICATION_LABELS
        }

        if not gt_texts:
            return math.nan, math.nan, math.nan

        true_positives = len(extracted_texts & gt_texts)
        false_positives = len(extracted_texts - gt_texts)
        false_negatives = len(gt_texts - extracted_texts)

        precision = true_positives / (true_positives + false_positives) \
            if (true_positives + false_positives) > 0 else 0.0
        recall = true_positives / (true_positives + false_negatives) \
            if (true_positives + false_negatives) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) \
            if (precision + recall) > 0 else 0.0
        return precision, recall, f1

    @staticmethod
    def _normalize_entity_text(text: str) -> str:
        if not text:
            return ""
        return re.sub(r"[^a-z0-9]+", "", text.lower())

    @classmethod
    def _compute_normalized_metrics(cls, extracted: list, ground_truth: list) -> tuple:
        extracted_texts = {
            cls._normalize_entity_text(e["text"]) for e in extracted
            if str(e.get("label", "")) in MEDICATION_LABELS
        }
        gt_texts = {
            cls._normalize_entity_text(e["text"]) for e in ground_truth
            if str(e.get("label", "")) in MEDICATION_LABELS
        }
        extracted_texts.discard("")
        gt_texts.discard("")

        if not gt_texts:
            return math.nan, math.nan, math.nan

        true_positives = len(extracted_texts & gt_texts)
        false_positives = len(extracted_texts - gt_texts)
        false_negatives = len(gt_texts - extracted_texts)
        precision = true_positives / (true_positives + false_positives) \
            if (true_positives + false_positives) > 0 else 0.0
        recall = true_positives / (true_positives + false_negatives) \
            if (true_positives + false_negatives) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) \
            if (precision + recall) > 0 else 0.0
        return precision, recall, f1
