# Pre-registered decision rule: W14 replication batch

Committed before the overnight runner existed and before any replication output was
produced. Nothing below may be changed after the run starts.

## Reference result

AMR handwritten × TrOCR-large-handwritten × `d4data/biomedical-ner-all`, on the 47
documents every arm calibrates (`results/exchangeability_matched/gaps.csv`):

- real OCR keeps **15.8%** of reference mentions (strict retention);
- the four CER-calibrated simulator arms keep **6.5–7.7%**;
- all four pooled gap intervals exclude zero, with simulated < real.

## Primary metric, per setting

The pooled (split `all`) strict-retention gap, simulated − real, for each of the four arms
(uniform-naive, uniform-fitted, clustered-naive, clustered-fitted). It is read from that
setting's `gaps.csv` (scope `all`, metric `retention`) with its paired cluster-bootstrap
95% interval: 10,000 resamples, seed 20260906. Clusters are contributors on AMR and
templates on ClinOCR.

## Verdict

- **HOLDS**: all four pooled intervals exclude zero, with simulated < real.
- **VANISHES**: all four pooled intervals include zero.
- **MIXED**: anything else, including an interval that excludes zero with
  simulated > real. Reported per arm, with no summary verdict.
- **INCOMPLETE**: fewer than four arms reported. The rule is not applied.

The rule is implemented as `scripts/replication_tools.py::verdict` and unit-tested.

Held-out-split results are reported but **do not decide the verdict**. Five contributors
on AMR, or three templates on ClinOCR, are too few for reliable cluster-bootstrap coverage.

## Consequences

- **AMR × Tesseract HOLDS**: the single-engine limitation is largely removed.
- **AMR × Tesseract VANISHES**: the claim narrows to "TrOCR on handwriting", and the
  abstract and conclusion change.
- **Second extractor**: HOLDS largely removes the single-extractor limitation. VANISHES
  makes the result extractor-specific, and that is stated.
- **ClinOCR settings**: HOLDS extends the result to a second corpus and other error levels.
  VANISHES or MIXED bounds it to handwritten AMR. Either way it is reported in the
  replication table.

## Fixed protocol (not tuned on any new output)

- 4 arms (2 placements × 2 operation mixes).
- Per-document bisection on damage rate to the real CER, ±0.01, K = 20.
- `d4data/biomedical-ner-all` at revision `015a4050`, windowed at 510 tokens. The second
  extractor uses its own pinned revision.
- Multiset match of normalised entity strings, with no labels and no positions.
- Common-document rule: only documents every arm calibrates.
- Error profiles are refit per setting from that setting's training groups:
  - AMR: the same 10 / 5 contributor split as the reference;
  - ClinOCR: templates 1, 2, 5, 7, 8 train and 3, 4, 6 held out
    (`clinocr_template_split.json`).
