# On the Non-Exchangeability of Synthetic and Real OCR Noise

Code and result tables for the paper *On the Non-Exchangeability of Synthetic and Real OCR Noise: A Matched-Error-Rate Study of Clinical Entity Extraction*.

The study asks whether synthetic character noise, calibrated to the same character error rate (CER) as real OCR, has the same effect on clinical entity extraction. On 47 handwritten documents that all four simulators could match, real OCR (TrOCR) kept 15.8% of the reference mentions and the simulators kept 6.5–7.7%.

## Contents

| Path | What it holds |
|---|---|
| `src/` | OCR engines, text normalisation, entity extraction, the four noise generators, run records |
| `scripts/` | The pipeline, the bootstrap analysis, the replications and the independent verification scripts |
| `posthoc_analyses/` | Excluded documents, CER without off-page text, gap by CER band, gold-subset scorer |
| `configs/` | Settings behind the primary result |
| `splits/` | Document IDs, training and held-out contributors (coded C01–C15), and which documents each arm matched |
| `results/` | Numeric result tables and the two rule files |
| `tests/` | Unit tests |

## Setup

Python 3.12 and Tesseract 5.5 are needed.

```
pip install -r requirements.txt
```

## Data and models

No dataset text, images, OCR output or model weights are included. Get them from their sources and follow each licence.

| Resource | Source | Put it in |
|---|---|---|
| African Medical Records (AMR), CC-BY-4.0 | Hugging Face dataset `Nigeria-Health-data-OCR-pipeline/African-Medical-Records`, revision `fa27d29dae4128ac45f035fd580928c84bec4e98` | `data/ocr_benchmarks/african_medical_records/` |
| ClinOCR-Bench, MIT | Hugging Face dataset `ClinOCR-Bench/ClinOCR-Bench`, revision `cb7c0c48a4f3d1c9054fb6548ccef84768983472` | `data/ocr_benchmarks/clinocr_bench/` |
| FUNSD test split, non-commercial research and education use | <https://guillaumejaume.github.io/FUNSD/> | `data/ocr_benchmarks/funsd/testing_data/` |
| TrOCR | `microsoft/trocr-large-handwritten`, revision `e68501f437cd2587ae5d68ee457964cac824ddee` | local folder, passed as `--trocr-model` |
| Main extractor | `d4data/biomedical-ner-all`, revision `015a4050c9ac99722e61c547aa9b4282bcbedc7f` | Hugging Face cache |
| Second extractor | `samrawal/bert-base-uncased_clinical-ner`, revision `5db48a44e7e04d9b0e95b8209c0e4b0f4c29cc6d` | Hugging Face cache |

Example:

```
huggingface-cli download Nigeria-Health-data-OCR-pipeline/African-Medical-Records --repo-type dataset --revision fa27d29dae4128ac45f035fd580928c84bec4e98 --local-dir data/ocr_benchmarks/african_medical_records
```

The dictionary-based extractor also needs a drug-term mapping based on SNOMED CT (`data/snomed_mapping.csv`). It is not included. The commands below do not use it, because they select the transformer extractor.

## Run the primary analysis

```
python scripts/run_real_ocr_benchmark.py --trocr-model <TrOCR folder> --tesseract-exe <path to tesseract>
python scripts/analyze_error_structure.py
python scripts/run_simulator_calibration.py --match-real --output-dir results/simulator_calibration_matched
python scripts/build_simulated_corpora.py --calibration-dir results/simulator_calibration_matched --output-dir results/simulated_corpora_matched
python scripts/run_ocr_propagation.py --benchmark-dir results/simulated_corpora_matched --output-dir results/simulator_propagation_matched --extractors transformer
python scripts/analyze_exchangeability.py --propagation-dir results/simulator_propagation_matched --calibration-dir results/simulator_calibration_matched --output-dir results/exchangeability_matched
```

These steps write to `results/`. Where a script will not replace an existing table, use a new output folder or its `--overwrite` option. The analysis steps need the per-document files written by the earlier steps, which are not distributed because they contain document text.

The replications are driven by `scripts/run_replication_overnight.sh`. It expects a clean git checkout and commits each finished stage locally, so run it in a separate clone. In file names and comments, "W14" is the project's label for the replications and their diagnostics.

Tests:

```
python -m pytest tests
```

## Where the paper's numbers are

| Paper | File |
|---|---|
| Table 4 and the error profile | `results/error_structure/summary.json` |
| Table 5 and the gaps behind Table 6 | `results/exchangeability_matched/gaps.csv` |
| Replications (Section 4.6) | `results/replication/replication_table.csv` and the `gaps.csv` files below it |
| Off-page text adjustment and CER bands (Section 4.5) | `results/posthoc/offpage_cer/`, `results/posthoc/cer_bands/` |
| Excluded documents (Section 4.7) | `results/posthoc/excluded_documents/` |

The gold subset (10 documents, 232 mentions) has model-assisted labels verified by one author. The annotation files contain document text and are not included.

## Analyses fixed in advance

The replication decision rule (`results/replication/DECISION_RULE.md`, written 12 Nov 2026) and diagnostic rules (`results/diagnostics/DIAGNOSTIC_RULES.md`, 13 Nov 2026) were fixed before those analyses were run; the primary analysis was not pre-registered. The dates come from the authors' local version history, and the rules were not deposited in a public registry. The diagnostic rules were written after the replication results were known, as that file states. Everything in `posthoc_analyses/` is post hoc.

## Licence

Datasets and models keep their own licences.
