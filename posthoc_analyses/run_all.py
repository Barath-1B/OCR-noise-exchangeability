"""One command for post hoc analyses 3 and 7.

    .venv\\Scripts\\python.exe posthoc_analyses\\run_all.py            (full run)
    .venv\\Scripts\\python.exe posthoc_analyses\\run_all.py --smoke    (3-document check, minutes)

Writes ONLY under posthoc_analyses/output/<final|smoke>/. Never modifies
results/, scripts/, src/, data/ or any paper file. Re-running skips steps that
finished (each step leaves a _STEP_DONE.json); pass --force to redo them.
"""
from __future__ import annotations

import argparse
import datetime as dt
import platform
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for p in (ROOT, ROOT / "scripts", HERE):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from _common import log, run, set_log, PY  # noqa: E402


def keep_awake() -> None:
    """Ask Windows not to sleep while this process runs (reverts when it exits)."""
    if sys.platform == "win32":
        try:
            import ctypes
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
            log("asked Windows to stay awake while this runs")
        except Exception as exc:  # pragma: no cover
            log(f"could not set keep-awake ({exc}); make sure the PC does not sleep")


def preflight(device_arg: str) -> int:
    """Check packages, inputs and the extractor before anything long starts. Returns device index."""
    log(f"python {platform.python_version()} at {PY}")
    missing = []
    for mod in ("numpy", "pandas", "scipy", "Levenshtein", "PIL", "torch", "transformers"):
        try:
            __import__(mod)
        except Exception as exc:
            missing.append(f"{mod} ({exc})")
    if missing:
        raise RuntimeError("missing packages: " + "; ".join(missing)
                           + ". Use the project's .venv (run_all.bat does this).")
    import torch
    import transformers
    log(f"torch {torch.__version__}, transformers {transformers.__version__}, "
        f"CUDA available: {torch.cuda.is_available()}")
    if device_arg == "cpu":
        device = -1
    elif device_arg == "auto":
        device = 0 if torch.cuda.is_available() else -1
    else:
        device = int(device_arg)
    if device >= 0:
        log(f"using GPU cuda:{device} ({torch.cuda.get_device_name(device)})")
    else:
        log("using CPU for the extractor (the paper's own run was CPU)")

    from analysis7_cer_robustness import ORIG  # noqa: E402
    for k, p in ORIG.items():
        if not p.exists():
            raise FileNotFoundError(f"missing input {k}: {p}")
        log(f"input ok: {p.relative_to(ROOT)}")

    from run_ocr_propagation import NER_REVISION  # noqa: E402
    from src.pipeline.stage5_ner_transformer import TransformerNERStage  # noqa: E402
    t0 = time.time()
    try:
        stage = TransformerNERStage("d4data/biomedical-ner-all", revision=NER_REVISION, device=device)
        ents = stage._extract_entities("patient was given paracetamol 500 mg for fever and headache")
    except Exception as exc:
        raise RuntimeError(
            "could not load the pinned extractor d4data/biomedical-ner-all@"
            f"{NER_REVISION[:8]} from the local Hugging Face cache ({exc}). It must already be "
            "downloaded on this PC, exactly as for the paper's run.") from exc
    log(f"extractor loads from cache and runs ({time.time() - t0:.1f}s); test entities: {list(ents)[:6]}")
    return device


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--smoke", action="store_true", help="tiny 3-document run to check everything works")
    ap.add_argument("--device", default="auto", help="auto (GPU if torch sees one, else CPU), cpu, or a GPU index")
    ap.add_argument("--only", choices=("3", "7"), help="run only one analysis")
    ap.add_argument("--force", action="store_true", help="redo steps that already finished")
    args = ap.parse_args()

    run_name = "smoke" if args.smoke else "final"
    out = HERE / "output" / run_name
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = out / "logs" / f"run_{stamp}.log"
    set_log(log_path)
    status_path = out / "RUN_STATUS.txt"
    log(f"post hoc analyses: run '{run_name}', log {log_path.relative_to(ROOT)}")
    keep_awake()
    t_start = time.time()
    status = {}
    try:
        device = preflight(args.device)
    except Exception as exc:
        log(f"PREFLIGHT FAILED: {exc}")
        status_path.write_text(f"FAILED in preflight: {exc}\nlog: {log_path}\n", encoding="utf-8")
        return 1

    if args.only in (None, "3"):
        log("=== Analysis 3: selection bias (excluded 15 vs matched 47) ===")
        try:
            run([PY, HERE / "analysis3_selection_bias.py", "--output-dir", out / "analysis3"], "analysis 3")
            status["analysis3"] = f"OK  -> {(out / 'analysis3' / 'SUMMARY.md').relative_to(ROOT)}"
        except Exception as exc:
            status["analysis3"] = f"FAILED: {exc}"
            log(traceback.format_exc())

    if args.only in (None, "7"):
        log("=== Analysis 7: CER robustness (off-page text removed) ===")
        cmd = [PY, HERE / "analysis7_cer_robustness.py", "--output-dir", out / "analysis7",
               "--device", str(device)]
        if args.smoke:
            cmd.append("--smoke")
        if args.force:
            cmd.append("--force")
        try:
            run(cmd, "analysis 7")
            status["analysis7"] = f"OK  -> {(out / 'analysis7' / 'SUMMARY.md').relative_to(ROOT)}"
        except Exception as exc:
            status["analysis7"] = f"FAILED: {exc} (re-run the same command to resume; finished steps are skipped)"
            log(traceback.format_exc())

    hours = (time.time() - t_start) / 3600
    lines = [f"run: {run_name}   finished: {dt.datetime.now():%Y-%m-%d %H:%M}   took: {hours:.2f} h",
             *(f"{k}: {v}" for k, v in status.items()), f"log: {log_path.relative_to(ROOT)}"]
    status_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    log("\n" + "\n".join(lines))
    return 0 if all(v.startswith("OK") for v in status.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
