#!/usr/bin/env bash
# Overnight W14 replication batch: one engine, one corpus and one extractor are each
# varied in turn under the fixed protocol of the committed *_matched results.
#
#   Stage 0  preflight (regressions, verifier, smoke). Any failure -> PREFLIGHT_FAILED, exit.
#   Stage 1  AMR x Tesseract                       (+ engine pair against TrOCR)
#   Stage 2  second extractor on the AMR x TrOCR arms
#   Stage 3  ClinOCR poor-quality x Tesseract      (template-clustered)
#   Stage 4  ClinOCR handwriting-font x Tesseract
#   Stage 5  ClinOCR normal print x Tesseract
#
# Run from the repository root, detached:
#   nohup bash scripts/run_replication_overnight.sh > results/replication/_runner_stdout.log 2>&1 &
#
# Every completed stage is committed, so the next stage's manifest records a clean
# worktree and a commit that contains every earlier output. A stage whose
# manifest.json (or verify.ok) exists is skipped, so a rerun resumes. Verdicts follow
# results/replication/DECISION_RULE.md, committed before this script existed.
set -u
cd "$(dirname "$0")/.."

PY=${PY:-python}
export PYTHONIOENCODING=utf-8 PYTHONUNBUFFERED=1

REP=results/replication
LOG=$REP/run_log.txt
SMOKE=$REP/_smoke
SPLIT=$REP/clinocr_template_split.json
D4_REV=015a4050c9ac99722e61c547aa9b4282bcbedc7f
X2_MODEL=samrawal/bert-base-uncased_clinical-ner
X2_REV=5db48a44e7e04d9b0e95b8209c0e4b0f4c29cc6d
MIN_FREE_KB=$((5 * 1024 * 1024))

# Fixed protocol. Smoke lowers these for itself only.
K=20
B=10000
COMMIT=1
FAILED_SETTINGS=()

mkdir -p "$REP"
log() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }

# --------------------------------------------------------------------------- #
# guards
# --------------------------------------------------------------------------- #
rm -f "$REP/PREFLIGHT_FAILED"
log "==== W14 replication run: head=$(git rev-parse HEAD) branch=$(git rev-parse --abbrev-ref HEAD)"
if [ -n "$(git status --porcelain)" ]; then
    log "REFUSING TO START: worktree is dirty"
    git status --porcelain | tee -a "$LOG"
    exit 2
fi
free_kb=$(df -Pk . | awk 'NR==2 {print $4}')
if [ "${free_kb:-0}" -lt "$MIN_FREE_KB" ]; then
    log "REFUSING TO START: ${free_kb} KB free, need ${MIN_FREE_KB} KB"
    exit 2
fi
if [ ! -d data/ocr_benchmarks/african_medical_records ] || [ ! -d data/ocr_benchmarks/clinocr_bench ]; then
    log "REFUSING TO START: data/ocr_benchmarks missing (gitignored; link it into this worktree)"
    exit 2
fi
log "free disk ${free_kb} KB; python $PY; K=$K bootstrap=$B; seeds calibration=20260907 bootstrap=20260906"

# --------------------------------------------------------------------------- #
# stage plumbing
# --------------------------------------------------------------------------- #
is_clean() { [ -z "$(git status --porcelain)" ]; }

commit() {  # message path...
    [ "$COMMIT" = 1 ] || return 0
    local message=$1; shift
    git add -- "$@" >>"$LOG" 2>&1 || return 1
    if ! git diff --cached --quiet; then
        git commit -q -m "$message" >>"$LOG" 2>&1 || return 1
    fi
    is_clean || log "WARNING: worktree not clean after commit: $(git status --porcelain | tr '\n' ' ')"
}

park() {  # move a partial output out of the way, into the ignored _partial/
    mkdir -p "$REP/_partial"
    mv "$1" "$REP/_partial/$(echo "$1" | tr '/' '_').$(date +%Y%m%d%H%M%S)"
}

run_stage() {  # label output-dir command...
    local label=$1 out=$2; shift 2
    if [ -f "$out/manifest.json" ]; then
        log "SKIP $label: already complete ($out)"
        return 0
    fi
    [ -d "$out" ] && park "$out"
    log "START $label head=$(git rev-parse --short HEAD) clean=$(is_clean && echo yes || echo NO) out=$out"
    log "  cmd: $*"
    local started=$SECONDS
    "$@" >>"$LOG" 2>&1
    local status=$?
    log "END $label exit=$status elapsed=$((SECONDS - started))s"
    if [ "$status" -ne 0 ] || [ ! -f "$out/manifest.json" ]; then
        [ -d "$out" ] && park "$out"
        return 1
    fi
    commit "data: replication $label" "$out"
}

verify_stage() {  # label exchangeability-dir verifier-args...
    local label=$1 ex=$2; shift 2
    if [ -f "$ex/verify.ok" ]; then
        log "SKIP $label verify: already OK"
        return 0
    fi
    log "START $label verify"
    "$PY" scripts/verify_exchangeability.py --exchangeability-dir "$ex" "$@" >"$ex/verify.txt" 2>&1
    local status=$?
    cat "$ex/verify.txt" >>"$LOG"
    log "END $label verify exit=$status"
    if [ "$status" -ne 0 ]; then
        commit "data: replication $label verifier FAILED" "$ex/verify.txt"
        return 1
    fi
    date -u +%FT%TZ >"$ex/verify.ok"
    commit "data: replication $label verified" "$ex/verify.txt" "$ex/verify.ok"
}

# Full pipeline for one setting: error structure -> calibration -> corpora ->
# propagation -> exchangeability -> verifier.
setting() {  # name benchmark-dir condition contributor|template [base-dir]
    local name=$1 bench=$2 condition=$3 group=$4 base=${5:-$REP}
    local out=$base/$name
    local structure=$out/error_structure/summary.json
    local g=() p=() e=()
    if [ "$group" = template ]; then
        g=(--group-by template)
        p=(--clinocr-pair-keys)
        e=(--group-by template --split-file "$SPLIT")
    fi
    log "  $name: benchmark=$bench condition=$condition group=$group"

    run_stage "$name error_structure" "$out/error_structure" \
        "$PY" scripts/analyze_error_structure.py --benchmark-dir "$bench" --condition "$condition" \
        --output-dir "$out/error_structure" ${e[@]+"${e[@]}"} || return 1

    if [ "$name" = amr_tesseract ] && [ "$base" = "$REP" ]; then
        "$PY" scripts/replication_tools.py same-split "$structure" results/error_structure/summary.json \
            >>"$LOG" 2>&1 || { log "FAILED $name: contributor split differs from the TrOCR study"; return 1; }
    fi

    run_stage "$name calibration" "$out/calibration" \
        "$PY" scripts/run_simulator_calibration.py --match-real --benchmark-dir "$bench" \
        --condition "$condition" --error-structure "$structure" --output-dir "$out/calibration" \
        --realizations "$K" ${g[@]+"${g[@]}"} || return 1

    run_stage "$name corpora" "$out/corpora" \
        "$PY" scripts/build_simulated_corpora.py --calibration-dir "$out/calibration" \
        --benchmark-dir "$bench" --condition "$condition" --error-structure "$structure" \
        --output-dir "$out/corpora" || return 1

    run_stage "$name propagation" "$out/propagation" \
        "$PY" scripts/run_ocr_propagation.py --benchmark-dir "$out/corpora" --output-dir "$out/propagation" \
        --extractors transformer --ner-revision "$D4_REV" --bootstrap-samples "$B" ${p[@]+"${p[@]}"} || return 1

    run_stage "$name exchangeability" "$out/exchangeability" \
        "$PY" scripts/analyze_exchangeability.py --propagation-dir "$out/propagation" \
        --calibration-dir "$out/calibration" --error-structure "$structure" \
        --output-dir "$out/exchangeability" --bootstrap-samples "$B" ${g[@]+"${g[@]}"} || return 1
    log "  $name $("$PY" scripts/replication_tools.py counts "$out/exchangeability")"

    verify_stage "$name" "$out/exchangeability" --propagation-dir "$out/propagation" \
        --calibration-dir "$out/calibration" --error-structure "$structure" ${g[@]+"${g[@]}"}
}

# results/simulated_corpora_matched/per_document.csv is gitignored by design: it is
# regenerated from the committed calibration and must hash to the sha256 pinned in
# its committed manifest -- the exact file the reference propagation consumed.
regenerate_trocr_corpora() {  # output-dir
    local out=$1
    run_stage "trocr corpora regeneration" "$out" \
        "$PY" scripts/build_simulated_corpora.py --calibration-dir results/simulator_calibration_matched \
        --output-dir "$out" || return 1
    "$PY" scripts/replication_tools.py sha-matches "$out/per_document.csv" \
        results/simulated_corpora_matched/manifest.json outputs.per_document_sha256 >>"$LOG" 2>&1
}

# The AMR x TrOCR simulated arms, re-extracted with the second extractor.
second_extractor() {  # base-dir corpora-dir
    local out=$1/second_extractor corpora=$2
    run_stage "second_extractor propagation" "$out/propagation" \
        "$PY" scripts/run_ocr_propagation.py --benchmark-dir "$corpora" --output-dir "$out/propagation" \
        --extractors transformer --ner-model "$X2_MODEL" --ner-revision "$X2_REV" \
        --bootstrap-samples "$B" || return 1
    run_stage "second_extractor exchangeability" "$out/exchangeability" \
        "$PY" scripts/analyze_exchangeability.py --propagation-dir "$out/propagation" \
        --calibration-dir results/simulator_calibration_matched \
        --error-structure results/error_structure/summary.json \
        --output-dir "$out/exchangeability" --bootstrap-samples "$B" || return 1
    log "  second_extractor $("$PY" scripts/replication_tools.py counts "$out/exchangeability")"
    verify_stage second_extractor "$out/exchangeability" --propagation-dir "$out/propagation" \
        --calibration-dir results/simulator_calibration_matched \
        --error-structure results/error_structure/summary.json
}

# Both engines' gaps on the documents common to TrOCR's and Tesseract's arms.
engine_pair() {
    local tess=$REP/amr_tesseract pair=$REP/amr_tesseract/engine_pair
    if [ ! -f "$pair/documents.txt" ]; then
        "$PY" scripts/replication_tools.py common-docs results/simulator_calibration_matched/per_document.csv \
            "$tess/calibration/per_document.csv" --out "$pair/documents.txt" >>"$LOG" 2>&1 || return 1
        commit "data: replication engine-pair document set" "$pair/documents.txt"
    fi
    log "  engine pair: $(wc -l <"$pair/documents.txt") documents"
    run_stage "engine_pair trocr" "$pair/trocr" \
        "$PY" scripts/analyze_exchangeability.py --propagation-dir results/simulator_propagation_matched \
        --calibration-dir results/simulator_calibration_matched \
        --error-structure results/error_structure/summary.json --output-dir "$pair/trocr" \
        --bootstrap-samples "$B" --restrict-documents "$pair/documents.txt" || return 1
    verify_stage "engine_pair trocr" "$pair/trocr" --propagation-dir results/simulator_propagation_matched \
        --calibration-dir results/simulator_calibration_matched \
        --error-structure results/error_structure/summary.json \
        --restrict-documents "$pair/documents.txt" || return 1
    run_stage "engine_pair tesseract" "$pair/tesseract" \
        "$PY" scripts/analyze_exchangeability.py --propagation-dir "$tess/propagation" \
        --calibration-dir "$tess/calibration" --error-structure "$tess/error_structure/summary.json" \
        --output-dir "$pair/tesseract" --bootstrap-samples "$B" \
        --restrict-documents "$pair/documents.txt" || return 1
    verify_stage "engine_pair tesseract" "$pair/tesseract" --propagation-dir "$tess/propagation" \
        --calibration-dir "$tess/calibration" --error-structure "$tess/error_structure/summary.json" \
        --restrict-documents "$pair/documents.txt"
}

amr_tesseract() {
    local out=$REP/amr_tesseract
    if [ ! -f "$out/SETTING.json" ]; then
        mkdir -p "$out"
        cat >"$out/SETTING.json" <<'JSON'
{
  "setting": "AMR handwritten x Tesseract 5.5 x d4data/biomedical-ner-all",
  "benchmark_dir": "results/real_ocr_baselines/tesseract_handwritten",
  "condition": "handwritten_clinical",
  "error_profile": "REFIT from Tesseract's own aligned errors on the 10 training contributors; TrOCR's profile is NOT reused",
  "contributor_split": "identical to the TrOCR study (10 train / 5 held out); asserted by replication_tools.py same-split before calibration",
  "protocol": "4 arms, per-document bisection to real CER +-0.01, K=20, windowed d4data@015a4050, paired contributor-clustered bootstrap 10000 resamples seed 20260906, common-document rule"
}
JSON
        commit "data: replication amr_tesseract setting record" "$out/SETTING.json"
    fi
    setting amr_tesseract results/real_ocr_baselines/tesseract_handwritten handwritten_clinical contributor || return 1
    engine_pair
}

# --------------------------------------------------------------------------- #
# stage 0: preflight
# --------------------------------------------------------------------------- #
preflight_fail() {
    echo "$(date '+%F %T') $1" >"$REP/PREFLIGHT_FAILED"
    log "PREFLIGHT FAILED: $1"
    exit 1
}

preflight() {
    log "==== STAGE 0: preflight"
    rm -rf "$SMOKE"
    mkdir -p "$SMOKE"
    local saved_commit=$COMMIT
    COMMIT=0

    log "a0. fetch pinned extractor snapshots"
    "$PY" scripts/replication_tools.py fetch-models >>"$LOG" 2>&1 \
        || preflight_fail "a0: pinned extractor snapshots incomplete or download failed (see run_log.txt)"

    log "a. default exchangeability must reproduce results/exchangeability_matched byte for byte"
    "$PY" scripts/analyze_exchangeability.py --propagation-dir results/simulator_propagation_matched \
        --calibration-dir results/simulator_calibration_matched --output-dir "$SMOKE/regress_exchangeability" \
        --error-structure results/error_structure/summary.json >>"$LOG" 2>&1 \
        || preflight_fail "a: default exchangeability re-run crashed"
    for file in gaps.csv summary.json; do
        "$PY" scripts/replication_tools.py same-text "$SMOKE/regress_exchangeability/$file" \
            "results/exchangeability_matched/$file" >>"$LOG" 2>&1 \
            || preflight_fail "a: $file differs from results/exchangeability_matched"
    done

    log "a1. committed calibration must regenerate the TrOCR corpora byte for byte (gitignored; sha256 pinned)"
    regenerate_trocr_corpora "$SMOKE/trocr_corpora" \
        || preflight_fail "a1: regenerated corpora do not match the sha256 pinned in results/simulated_corpora_matched/manifest.json"

    log "a2. calibration at HEAD must reproduce committed calibration rows"
    local regress_docs
    regress_docs=$("$PY" scripts/replication_tools.py regression-docs results/simulator_calibration_matched/per_document.csv)
    log "  documents: $regress_docs"
    # shellcheck disable=SC2086  # word splitting of the id list is intended
    "$PY" scripts/replication_tools.py subset results/real_ocr_benchmark/per_document.csv \
        "$SMOKE/regress_calibration_bench/per_document.csv" --condition handwritten_clinical \
        --documents $regress_docs >>"$LOG" 2>&1 || preflight_fail "a2: subset failed"
    "$PY" scripts/run_simulator_calibration.py --match-real --benchmark-dir "$SMOKE/regress_calibration_bench" \
        --error-structure results/error_structure/summary.json --output-dir "$SMOKE/regress_calibration" \
        >>"$LOG" 2>&1 || preflight_fail "a2: calibration re-run crashed"
    "$PY" scripts/replication_tools.py compare "$SMOKE/regress_calibration/per_document.csv" \
        results/simulator_calibration_matched/per_document.csv --key document_id generator >>"$LOG" 2>&1 \
        || preflight_fail "a2: calibration per_document rows differ from the committed (dirty-worktree) artifact"
    "$PY" scripts/replication_tools.py compare "$SMOKE/regress_calibration/realizations.csv" \
        results/simulator_calibration_matched/realizations.csv --key document_id generator realization \
        >>"$LOG" 2>&1 || preflight_fail "a2: calibration realizations differ from the committed artifact"

    log "a3. re-downloaded d4data must reproduce committed propagation rows"
    local model_docs
    model_docs=$("$PY" scripts/replication_tools.py model-docs "$SMOKE/trocr_corpora/per_document.csv")
    log "  documents: $model_docs"
    # shellcheck disable=SC2086
    "$PY" scripts/replication_tools.py subset "$SMOKE/trocr_corpora/per_document.csv" \
        "$SMOKE/regress_model_corpora/per_document.csv" --condition-suffix _k00 \
        --documents $model_docs >>"$LOG" 2>&1 || preflight_fail "a3: subset failed"
    "$PY" scripts/run_ocr_propagation.py --benchmark-dir "$SMOKE/regress_model_corpora" \
        --output-dir "$SMOKE/regress_model" --extractors transformer --ner-revision "$D4_REV" \
        --bootstrap-samples 200 >>"$LOG" 2>&1 || preflight_fail "a3: propagation with d4data crashed"
    "$PY" scripts/replication_tools.py compare "$SMOKE/regress_model/per_document.csv" \
        results/simulator_propagation_matched/per_document.csv --key condition document_id extractor scope \
        --fields reference_entities hypothesis_entities retained lost spurious partial unrelated_spurious \
        retained_partial reference_entity_texts hypothesis_entity_texts >>"$LOG" 2>&1 \
        || preflight_fail "a3: re-downloaded d4data does not reproduce the committed entity rows"

    log "b. verifier on the committed matched results"
    "$PY" scripts/verify_exchangeability.py --exchangeability-dir results/exchangeability_matched \
        --propagation-dir results/simulator_propagation_matched \
        --calibration-dir results/simulator_calibration_matched >>"$LOG" 2>&1 \
        || preflight_fail "b: verifier did not print OK on the committed results"

    log "c. smoke: every stage end to end, K=2, 200 resamples, 5 documents"
    local saved_k=$K saved_b=$B
    K=2
    B=200
    local docs
    docs=$("$PY" scripts/replication_tools.py smoke-docs results/real_ocr_baselines/tesseract_handwritten/per_document.csv \
        --condition handwritten_clinical --group-by contributor)
    log "  amr_tesseract smoke documents: $docs"
    # shellcheck disable=SC2086
    "$PY" scripts/replication_tools.py subset results/real_ocr_baselines/tesseract_handwritten/per_document.csv \
        "$SMOKE/bench_amr_tesseract/per_document.csv" --condition handwritten_clinical --documents $docs \
        >>"$LOG" 2>&1 || preflight_fail "c: amr smoke subset failed"
    setting amr_tesseract "$SMOKE/bench_amr_tesseract" handwritten_clinical contributor "$SMOKE" \
        || preflight_fail "c: smoke failed for amr_tesseract (contributor mode)"

    docs=$("$PY" scripts/replication_tools.py smoke-docs results/image_conditions/per_document.csv \
        --condition clinocr_poor --group-by template)
    log "  clinocr_poor smoke documents: $docs"
    # shellcheck disable=SC2086
    "$PY" scripts/replication_tools.py subset results/image_conditions/per_document.csv \
        "$SMOKE/bench_clinocr/per_document.csv" --condition clinocr_poor --documents $docs \
        >>"$LOG" 2>&1 || preflight_fail "c: clinocr smoke subset failed"
    setting clinocr_poor "$SMOKE/bench_clinocr" clinocr_poor template "$SMOKE" \
        || preflight_fail "c: smoke failed for clinocr_poor (template mode)"

    # Two common documents and one with unmatched cells, so the verifier's
    # exclusion check has something to check.
    log "  second_extractor smoke documents: $regress_docs"
    # shellcheck disable=SC2086
    "$PY" scripts/replication_tools.py subset "$SMOKE/trocr_corpora/per_document.csv" \
        "$SMOKE/second_corpora/per_document.csv" --condition-suffix _k00 _k01 --documents $regress_docs \
        >>"$LOG" 2>&1 || preflight_fail "c: second-extractor smoke subset failed"
    second_extractor "$SMOKE" "$SMOKE/second_corpora" \
        || preflight_fail "c: smoke failed for the second extractor ($X2_MODEL@${X2_REV:0:8})"

    "$PY" scripts/replication_tools.py summary --replication-dir "$SMOKE" >>"$LOG" 2>&1 \
        && grep -q "W14 replication" "$SMOKE/SUMMARY.md" \
        || preflight_fail "c: SUMMARY.md did not render from smoke outputs"

    K=$saved_k
    B=$saved_b
    COMMIT=$saved_commit
    rm -rf "$SMOKE"
    is_clean || preflight_fail "worktree not clean after preflight: $(git status --porcelain | tr '\n' ' ')"
    log "PREFLIGHT PASSED"
}

# --------------------------------------------------------------------------- #
# stages 1-5
# --------------------------------------------------------------------------- #
run_setting() {  # name command...
    local name=$1; shift
    log "==== SETTING $name"
    if ! "$@"; then
        FAILED_SETTINGS+=("$name")
        log "SETTING $name FAILED; continuing with the next setting"
    fi
}

preflight
run_setting amr_tesseract amr_tesseract
second_extractor_full() {
    regenerate_trocr_corpora "$REP/second_extractor/corpora" || return 1
    second_extractor "$REP" "$REP/second_extractor/corpora"
}
run_setting second_extractor second_extractor_full
run_setting clinocr_poor setting clinocr_poor results/image_conditions clinocr_poor template
run_setting clinocr_handwriting setting clinocr_handwriting results/image_conditions clinocr_handwriting template
run_setting clinocr_normal setting clinocr_normal results/image_conditions clinocr_normal template

log "==== SUMMARY"
"$PY" scripts/replication_tools.py summary >>"$LOG" 2>&1 || FAILED_SETTINGS+=("summary")

rm -f "$REP/DONE" "$REP/FAILED"
if [ ${#FAILED_SETTINGS[@]} -eq 0 ]; then
    log "ALL STAGES COMPLETE"
    date -u +%FT%TZ >"$REP/DONE"
    marker=$REP/DONE
else
    log "FAILED SETTINGS: ${FAILED_SETTINGS[*]}"
    printf '%s\n' "${FAILED_SETTINGS[@]}" >"$REP/FAILED"
    marker=$REP/FAILED
fi
# run_log.txt is gitignored while the run writes it; force-stage the final copy.
git add -f "$LOG" >/dev/null 2>&1
final=("$marker")
[ -f "$REP/SUMMARY.md" ] && final+=("$REP/SUMMARY.md")
commit "data: replication run summary, log and $(basename "$marker")" "${final[@]}"
