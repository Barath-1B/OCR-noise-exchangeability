# Pre-registered diagnostic rules: W14 follow-up (D1–D5)

Committed before any diagnostic below was computed. Nothing in this file may be changed
after the first diagnostic output exists. Any deviation is recorded in DIAGNOSTICS.md
as a deviation, next to this file's original wording.

## Status of what is being tested

- The verdicts in `results/replication/DECISION_RULE.md` are final:
  - AMR × Tesseract VANISHES;
  - the four other settings HOLD.
- These diagnostics explain those verdicts. They cannot overturn them.

### Known when this file was written (disclosed, not hidden)

- Every value in `results/replication/SUMMARY.md` was known, because Step 1 of the
  previous session verified it. That includes:
  - the TrOCR common-47 gaps;
  - the Tesseract common-41 intervals;
  - the engine-pair gaps.
- The audit plan's W3 counts were known: 42 of 62 TrOCR transcripts contain web
  text; "1961" ×151, "navigation menu" ×44, "download as pdfprintable version" ×13.
- Nothing stratified by entity length, no boilerplate-filtered result, no CER-matched
  engine comparison, and nothing from D4 or D5 had been computed or looked at.
- Only file headers, code and the condition labels were inspected.

## Common machinery (all diagnostics)

- **Inputs, all read-only:**
  - `results/simulator_propagation_matched/per_document.csv` (AMR × TrOCR × d4data);
  - `results/replication/<setting>/propagation/per_document.csv`;
  - the matching `calibration/per_document.csv`;
  - `results/real_ocr_benchmark/per_document.csv`, which holds the raw TrOCR transcripts;
  - `results/real_ocr_baselines/tesseract_handwritten/per_document.csv`;
  - `results/image_conditions/per_document.csv`;
  - the saved simulated texts in `results/replication/<setting>/corpora/per_document.csv`.
    The TrOCR arms are in `results/replication/second_extractor/corpora/per_document.csv`,
    whose sha256 equals the pinned reference corpora.
- **No new OCR, calibration, corpus generation or extraction.** No diagnostic below
  re-runs extraction. Every count is recomputed from saved entity texts and saved texts.
- **Retention:**
  - the strict multiset match of normalised entity strings, exactly as
    `run_ocr_propagation.propagation_counts` (scope `all`);
  - per document, retained = Σ over strings min(reference count, hypothesis count);
  - simulated numerators are averaged over the 20 realizations before resampling.
- **Document sets:** the analysis's common-document rule. A document must be present
  in the real arm and converged in every arm, with unmatched cells taken from
  `calibration/per_document.csv`. This gives:
  - TrOCR common-47;
  - Tesseract common-41;
  - the 31-document engine pair from `amr_tesseract/engine_pair/documents.txt`.
- **Interval:**
  - `analyze_exchangeability.paired_clustered_bootstrap`, imported, not copied;
  - 10,000 resamples, percentile 95%;
  - clusters are contributors on AMR and templates on ClinOCR;
  - seed `seed_for(generator, -1.0, "all", <split>, "retention")`, derived from 20260906
    exactly as in the main analysis.
- **Self-check, which must pass before any output is written:**
  - the unstratified retention recomputed from the entity texts must equal the saved
    `retained` column on every row;
  - the unstratified pooled gaps and CIs must reproduce the corresponding `gaps.csv`
    rows to 1e-12.
- **"Gap vanishes":** all four pooled 95% CIs include 0.
- **"Gap survives":** all four pooled CIs exclude 0 with simulated < real.
- **Anything else is "mixed"**, reported per arm.
- **Small subsets:** a subset with fewer than 10 documents is reported as
  **uninformative**. It cannot trigger a framing.

## D1 (W10): entity length

- **Length:** the number of characters of the normalised entity string, `[a-z0-9]` only.
- **Strata:** 1–3, 4–7, 8+. The "≥4" filter is 4–7 ∪ 8+.
- **Settings:**
  - AMR × TrOCR, common-47;
  - AMR × Tesseract, common-41;
  - the engine pair (31 documents), both engines.
- **Reported per setting:**
  - the share of reference mentions per stratum;
  - real and per-arm retention per stratum;
  - the pooled gap with CI per stratum and for ≥4.
- **The TrOCR gap "survives ≥4"** if all four ≥4 CIs exclude 0 with simulated < real.
- **"Real-OCR advantage concentrated in 1–3":** the 1–3 stratum carries more than
  half of the summed real-minus-simulated retained-mention difference. Computed per
  arm, pooled over documents.

## D2 (W3): TrOCR boilerplate

### Line definition

- A **boilerplate line** is a line of a raw TrOCR transcript (split on newline) whose
  `normalize_text` form meets any one of these:
  - (a) it contains one of the named markers: `1961`, `navigation menu`,
    `download as pdf`, `printable version`;
  - (b) it is at least 4 characters long, appears in the TrOCR output of at least 3
    distinct documents, and is not a substring of any of the 62 normalised reference
    transcripts.
- Every line found by (b) is listed. None is dropped by hand.

### What is reported

- Documents affected, and boilerplate characters per document.
- **Boilerplate share of insertions:**
  - the aligned count is the `Levenshtein.editops` insertions on normalised text whose
    hypothesis position falls inside a boilerplate span, divided by all insertions;
  - the upper bound is boilerplate characters divided by all insertions.
- **Zero-boilerplate subset:** the 4-arm gaps on the common-47 documents with no
  boilerplate line, with the document count. Under 10 documents is uninformative.

### Spurious credit

- For each document and each retained string s with retained multiplicity r_s, count:
  - n_out, the non-overlapping occurrences of s in the alnum-only hypothesis with
    boilerplate lines removed;
  - n_in, the occurrences in the alnum-only boilerplate lines.
- Spurious credit for s = max(0, r_s − n_out) when n_in > 0, else 0.
- This is a lower bound on spurious credit, because a substring hit outside boilerplate
  is credited even when the extractor did not take it from there.
- Real retention is then recomputed without spurious credit, and the 4-arm gaps
  recomputed on common-47.

## D3: engine split

On the 31 paired documents:

- **Per document:** CER for each engine, which is the calibration target, i.e.
  normalised-text CER; real retention for each engine; and simulator retention for
  each engine and arm.
- **Matched-CER subset:** the documents with |CER_TrOCR − CER_Tesseract| ≤ 0.05.
  Per-engine 4-arm gaps are computed on it.
- **Bins:** own-engine CER < 0.55, 0.55–0.70, > 0.70. Per-engine pooled gaps per bin,
  with a CI only when the bin has at least 10 documents.

### "Split persists at matched CER"

- **Persists:** on the matched-CER subset (at least 10 documents), TrOCR survives and
  Tesseract vanishes.
- **CER-driven:** both engines get the same verdict there, whether survives or vanishes.
- **Otherwise inconclusive.**

### The F3 test, on two scales

**Absolute scale.**
- For each arm, the TrOCR common-47 pooled gap (pp) is set against the Tesseract
  common-41 CI lower bound.
- "Excluded" for an arm means the Tesseract lower bound > the TrOCR point gap.
- Caveat: an absolute gap below −6.0 pp is arithmetically impossible on Tesseract,
  whose real retention is 6.0%. This test is therefore near-vacuous, and it is
  reported but not sufficient on its own.

**Relative scale.**
- r = simulated / real − 1, as a pooled ratio of sums, with the same paired cluster
  bootstrap and seed.
- "Excluded" for an arm means the Tesseract r CI lower bound > the TrOCR common-47
  point r for that arm.

**Decision.**
- **A TrOCR-sized gap is excluded on Tesseract** only if it is excluded in all four
  arms on BOTH scales.
- If it is not excluded in any arm on either scale, the F3 condition holds.

### The 41 common documents

- From `amr_tesseract/calibration/per_document.csv`, list every unmatched (document, arm)
  cell with its target CER and best achieved CER.
- Give each arm's maximum achieved CER, and say which arm's ceiling removed which
  documents relative to the 50 at CER ≤ 0.80.

## D4: anomaly 7 (second extractor)

- **Documents shown:** the three common-47 documents with the most second-extractor
  reference mentions. For each: reference, real-OCR and clustered-fitted realization-0
  entity texts.
- **Reported:**
  - mentions per document (reference / real / simulated, per arm);
  - mean normalised mention length;
  - the share of mentions with 1–3 characters;
  - the share of document-realizations with zero simulated mentions;
  - the share of reference mentions that are not substrings of their own alnum-only
    reference text;
  - the same quantities for d4data on the same documents, for comparison;
  - real versus simulated retention for both extractors.

### Verdict

- **PIPELINE BUG** if any of these holds:
  - (i) more than 5% of reference mentions are not substrings of their own alnum-only
    reference text (decoding or offset breakage);
  - (ii) at least 50% of simulated document-realizations return zero mentions while
    the real arm returns mentions for the same documents (the extractor returns
    nothing on noise);
  - (iii) more than 20% of reference mentions are 1–2 characters long (sub-word
    fragments).
- **PLAUSIBLE** otherwise. The explanation is stated from the reported quantities;
  for example, longer mentions are less likely to survive i.i.d. damage intact.
- A BUG verdict means the extractor row in SUMMARY.md cannot be used.

## D5: anomaly 8 (ClinOCR normal)

### Display

- The three common-56 documents with the most d4data reference mentions.
- Shown per document:
  - raw reference and raw Tesseract (`image_conditions`);
  - normalised reference, normalised Tesseract, and clustered-fitted realization-0
    excerpts (`clinocr_normal/corpora`).

### Edit location

Computed with `Levenshtein.editops` on normalised text (the text CER was matched on
and the extractor reads), for the real arm and every simulated realization. Each edit
is classified as one of:

- **whitespace-only:** deletion or insertion of a space;
- **word-boundary:** a replacement between a space and an alphanumeric character;
- **inside-word:** any edit whose source and destination are alphanumeric or empty.

Also reported:

- the share of damaged reference positions in runs of 10 or more, a proxy for
  layout and reading-order damage;
- on the raw texts, the share of raw edits that are punctuation or newline. These are
  erased before CER for both arms.

### Entity touch

- Each reference mention is located in the alnum-only reference. The m-th mention of a
  string takes its m-th non-overlapping occurrence.
- The mention is mapped back to its span in the normalised reference.
- It is **touched** if any replace or delete hits a span position, or any insertion
  falls strictly inside the span.
- Reported: the fraction of reference mentions touched, for real and per arm, with
  simulated values averaged over realizations. Also the normalised-text CER, for real
  and per arm.

### Verdict

- **ARTIFACT (metric)** if both hold:
  - at least 50% of real normalised-text edits are whitespace-only;
  - the simulated arms' whitespace-only share is below half of real's.
  
  CER then counts edits the entity normalisation erases.
- **ARTIFACT (calibration)** if the mean simulated normalised-text CER differs from
  real's by more than 25% relative.
- **GENUINE PLACEMENT EFFECT** if neither artifact holds and simulated arms touch a
  larger fraction of reference mentions than real does in all four arms.
- **MIXED** otherwise.

## Framing (applied in this order)

1. **F2, ARTIFACT:** any one of these makes all four TrOCR pooled CIs include 0:
   - D1 ≥4;
   - D2 zero-boilerplate subset (at least 10 documents);
   - D2 without spurious credit.

   The headline is unsupported; stop and retarget.
2. **F1, ENGINE-SPECIFIC:** the TrOCR gap survives D1 ≥4 and both D2 recomputations
   (the subset counts only if it has at least 10 documents), AND a TrOCR-sized gap is
   excluded on Tesseract (D3, both scales, all four arms). The claim narrows to "TrOCR
   (LM-decoder) handwritten OCR".
3. **F3, UNDERPOWERED:** the TrOCR gap survives as in F1, but a TrOCR-sized gap is not
   excluded on Tesseract in at least one arm on at least one scale. The engine result
   is inconclusive, not a null.
4. **MIXED:** anything else. Reported per diagnostic, with no framing.

D4 and D5 do not enter the framing. They decide only whether the second-extractor and
ClinOCR-normal rows in SUMMARY.md are usable.
