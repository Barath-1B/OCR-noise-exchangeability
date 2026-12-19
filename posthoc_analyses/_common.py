"""Shared helpers: logging to file + console, subprocess with streamed output, step markers."""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent

_LOG = None


def set_log(path: Path) -> None:
    global _LOG
    path.parent.mkdir(parents=True, exist_ok=True)
    _LOG = open(path, "a", encoding="utf-8", buffering=1)


def log(msg: str = "") -> None:
    stamp = _dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{stamp}] {msg}"
    print(line, flush=True)
    if _LOG:
        _LOG.write(line + "\n")


def run(cmd: list[str], label: str) -> None:
    """Run a command from the repo root, streaming its output into the log. Raises on failure."""
    log(f"START {label}: {' '.join(str(c) for c in cmd)}")
    t0 = time.time()
    env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8")
    proc = subprocess.Popen([str(c) for c in cmd], cwd=ROOT, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                            errors="replace", env=env)
    assert proc.stdout is not None
    for line in proc.stdout:
        line = line.rstrip("\n")
        print(f"    {line}", flush=True)
        if _LOG:
            _LOG.write(f"    {line}\n")
    code = proc.wait()
    mins = (time.time() - t0) / 60
    if code != 0:
        log(f"FAILED {label} (exit {code}) after {mins:.1f} min")
        raise RuntimeError(f"{label} failed with exit code {code}")
    log(f"DONE  {label} in {mins:.1f} min")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def marker(step_dir: Path) -> Path:
    return step_dir / "_STEP_DONE.json"


def is_done(step_dir: Path) -> bool:
    return marker(step_dir).is_file()


def mark_done(step_dir: Path, info: dict) -> None:
    step_dir.mkdir(parents=True, exist_ok=True)
    info = dict(info, finished=_dt.datetime.now().isoformat(timespec="seconds"))
    marker(step_dir).write_text(json.dumps(info, indent=2), encoding="utf-8")


def guard_output(path: Path) -> None:
    """Refuse to write anywhere outside posthoc_analyses/output."""
    out_root = (HERE / "output").resolve()
    p = path.resolve()
    if out_root != p and out_root not in p.parents:
        raise RuntimeError(f"refusing to write outside {out_root}: {p}")


PY = sys.executable
