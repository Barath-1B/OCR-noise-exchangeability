# Synthetic vs. Real OCR Noise in Clinical Entity Extraction

![Conference](https://img.shields.io/badge/CARES_2027-accepted-1F6FB2)
![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.13-EE4C2C?logo=pytorch&logoColor=white)
![Transformers](https://img.shields.io/badge/Transformers-4.44-FFD21E)
![Tesseract](https://img.shields.io/badge/Tesseract-5.5-5A5A5A)

**Can synthetic noise stand in for real OCR errors if the error rate is the same? For TrOCR on handwritten clinical records, we find that it cannot.**

Code and result tables for the paper:

> **On the Non-Exchangeability of Synthetic and Real OCR Noise: A Matched-Error-Rate Study of Clinical Entity Extraction**\
> Barath M, Kethan Sai Vuppalapati, Aman Alok, Suresh Kumar\
> Sri Ramachandra Institute of Higher Education and Research\
> CARES 2027 (accepted)

## Contents

- [Overview](#overview)
- [Key findings](#key-findings)
- [Repository structure](#repository-structure)
- [Installation](#installation)
- [Data and models](#data-and-models)
- [Reproducing the primary result](#reproducing-the-primary-result)
- [Results map](#results-map)
- [Pre-specified and post hoc analyses](#pre-specified-and-post-hoc-analyses)
- [Citation](#citation)
- [Contact](#contact)

## Overview

Robustness studies often replace real OCR errors with synthetic character noise tuned to the same character error rate (CER). This repository tests whether that substitution preserves downstream clinical entity extraction.

Four text-level simulators (uniform or clustered damage; naive or fitted edit mix) are calibrated to the real TrOCR CER of each handwritten document and passed through the same transformer extractor as the real OCR output.

```mermaid
flowchart LR
    A[Handwritten page] --> B[TrOCR] --> C[Real OCR text]
    D[Reference transcript] --> E[Four noise simulators] --> F[Simulated text]
    C -- match CER per document --> E
    C --> G[Same entity extractor]
    F --> G
    G --> H[Compare entity retention]
```

## Key findings

On the 47 documents that all four simulators could match (15 contributors):

- **Synthetic noise is too harsh.** Real OCR keeps 15.8% of the reference entities, and the simulators keep only 6.5–7.7% at the same CER.
- **The gap is consistent.** All four pooled 95% contributor-clustered bootstrap intervals exclude zero. On the five held-out contributors, the intervals for the two clustered simulators include zero.
- **Better simulators help only a little.** Clustering the errors narrows the gap by about one percentage point, and the edit mix matters less.
- **The engine matters.** The gap was not found for Tesseract on the same handwriting, where engine and error rate are confounded.

The findings apply to TrOCR on handwriting at a high error rate (CER 55.5%).

## Repository structure

```
src/               OCR wrappers, text normalisation, entity extraction, noise generators
scripts/           Pipeline, calibration, bootstrap analysis, replications, verification
posthoc_analyses/  Excluded documents, off-page CER adjustment, CER bands, gold-subset scoring
configs/           Settings behind the primary result
splits/            Document IDs and the training / held-out contributor split (C01–C15)
results/           Numeric result tables and the replication / diagnostic rule files
tests/             Unit tests
```

## Installation

Requires Python 3.12 and Tesseract 5.5.

```bash
git clone https://github.com/Barath-1B/OCR-noise-exchangeability.git
cd OCR-noise-exchangeability
pip install -r requirements.txt
```

## Data and models

No dataset content, OCR output or model weights are distributed. Download them from their sources.

| Resource | Source | Location |
|---|---|---|
| African Medical Records (AMR) | HF dataset `Nigeria-Health-data-OCR-pipeline/African-Medical-Records` @ `fa27d29dae4128ac45f035fd580928c84bec4e98` | `data/ocr_benchmarks/african_medical_records/` |
| ClinOCR-Bench | HF dataset `ClinOCR-Bench/ClinOCR-Bench` @ `cb7c0c48a4f3d1c9054fb6548ccef84768983472` | `data/ocr_benchmarks/clinocr_bench/` |
| FUNSD (test split) | https://guillaumejaume.github.io/FUNSD/ | `data/ocr_benchmarks/funsd/testing_data/` |
| TrOCR | `microsoft/trocr-large-handwritten` @ `e68501f437cd2587ae5d68ee457964cac824ddee` | passed via `--trocr-model` |
| Main extractor | `d4data/biomedical-ner-all` @ `015a4050c9ac99722e61c547aa9b4282bcbedc7f` | Hugging Face cache |
| Second extractor | `samrawal/bert-base-uncased_clinical-ner` @ `5db48a44e7e04d9b0e95b8209c0e4b0f4c29cc6d` | Hugging Face cache |

## Reproducing the primary result

```bash
python scripts/run_real_ocr_benchmark.py --trocr-model <path> --tesseract-exe <path>
python scripts/analyze_error_structure.py
python scripts/run_simulator_calibration.py --match-real --output-dir results/simulator_calibration_matched
python scripts/build_simulated_corpora.py --calibration-dir results/simulator_calibration_matched --output-dir results/simulated_corpora_matched
python scripts/run_ocr_propagation.py --benchmark-dir results/simulated_corpora_matched --output-dir results/simulator_propagation_matched --extractors transformer
python scripts/analyze_exchangeability.py --propagation-dir results/simulator_propagation_matched --calibration-dir results/simulator_calibration_matched --output-dir results/exchangeability_matched
```

Replications are run with `scripts/run_replication_overnight.sh` (use a separate clone; it commits finished stages locally). "W14" in file names refers to the replication and diagnostic stage.

Run the tests with:

```bash
python -m pytest tests
```

## Results map

| Paper | File |
|---|---|
| Table 4, error profile | `results/error_structure/summary.json` |
| Tables 5–6 | `results/exchangeability_matched/gaps.csv` |
| Replications (Sec. 4.6) | `results/replication/replication_table.csv` |
| Off-page CER and CER bands (Sec. 4.5) | `results/posthoc/offpage_cer/`, `results/posthoc/cer_bands/` |
| Excluded documents (Sec. 4.7) | `results/posthoc/excluded_documents/` |

## Pre-specified and post hoc analyses

The replication decision rule (`results/replication/DECISION_RULE.md`, 12 Nov 2026) and diagnostic rules (`results/diagnostics/DIAGNOSTIC_RULES.md`, 13 Nov 2026) were fixed before those analyses were run. The primary analysis was not pre-registered. Everything in `posthoc_analyses/` is post hoc. The gold subset (10 documents, 232 mentions; model-assisted labels verified by one author) is not distributed because it contains document text.

## Citation

The paper has been accepted and is not yet published. Until the DOI is available, please cite it as:

```bibtex
@inproceedings{barath2027nonexchangeability,
  title     = {On the Non-Exchangeability of Synthetic and Real {OCR} Noise: A Matched-Error-Rate Study of Clinical Entity Extraction},
  author    = {Barath M and Vuppalapati, Kethan Sai and Alok, Aman and Kumar, Suresh},
  booktitle = {CARES 2027},
  year      = {2027},
  note      = {Accepted, to appear}
}
```

## Contact

For questions or problems, please [open an issue](https://github.com/Barath-1B/OCR-noise-exchangeability/issues).
