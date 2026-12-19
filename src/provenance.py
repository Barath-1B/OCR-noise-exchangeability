"""Run provenance: every result directory records how it was produced.

A result directory that cannot say which config, which commit, which inputs and
which seeds produced it is not independently checkable. `RunProvenance` collects
that record during a run and writes it, alongside a verbatim copy of the config,
into the run's own output directory.

Recorded, per P0 item 1:
  - a byte-for-byte copy of the configuration file, plus its sha256
  - the git commit, branch, and whether the worktree was clean
  - dependency versions actually imported at run time (not the lock file)
  - sha256 of every input file the run read
  - every random seed the run used
  - start / end timestamps and wall-clock duration
  - row counts (expected and actual) and failure counts
"""
from __future__ import annotations

import hashlib
import json
import platform
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable

TRACKED_PACKAGES = (
    "pandas", "numpy", "scipy", "yaml", "Levenshtein",
    "sklearn", "statsmodels", "jiwer", "transformers", "torch",
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_of_files(paths: Iterable[Path]) -> str:
    """Order-independent digest over a set of files (used for corpus hashing)."""
    digests = sorted(sha256_file(p) for p in paths)
    return hashlib.sha256("\n".join(digests).encode("utf-8")).hexdigest()


def _git(root: Path, *args: str) -> str:
    """Raw stdout, with only the trailing newline removed.

    Never .strip() porcelain output: `git status --porcelain` encodes the status in
    columns 1-2 and the path from column 4, so a worktree-modified entry is " M path".
    Stripping eats the leading space of the FIRST line only, after which slicing [3:]
    drops a character of the path -- which is how "data/..." was recorded as "ata/...".
    """
    try:
        return subprocess.run(
            ["git", *args], cwd=root, capture_output=True, text=True, timeout=30
        ).stdout.rstrip("\n")
    except Exception:  # pragma: no cover - git absent or not a repo
        return ""


def parse_porcelain(output: str) -> Dict[str, str]:
    """{path: two-character status code} from `git status --porcelain` output.

    Handles renames ("R  old -> new", keyed on the new path) and quoted paths.
    """
    entries: Dict[str, str] = {}
    for line in output.split("\n"):
        if len(line) < 4:
            continue
        code, path = line[:2], line[3:]
        if " -> " in path:
            path = path.split(" -> ", 1)[1]
        if path.startswith('"') and path.endswith('"'):
            path = path[1:-1]
        entries[path] = code
    return entries


def git_state(root: Path) -> Dict[str, Any]:
    entries = parse_porcelain(_git(root, "status", "--porcelain"))
    return {
        "commit": _git(root, "rev-parse", "HEAD"),
        "commit_short": _git(root, "rev-parse", "--short", "HEAD"),
        "branch": _git(root, "rev-parse", "--abbrev-ref", "HEAD"),
        "worktree_clean": not entries,
        "dirty_paths": dict(sorted(entries.items())),
    }


def dependency_versions() -> Dict[str, str]:
    versions: Dict[str, str] = {"python": sys.version.split()[0]}
    for name in TRACKED_PACKAGES:
        try:
            versions[name] = __import__(name).__version__
        except Exception:
            versions[name] = "not installed"
    return versions


class RunProvenance:
    def __init__(
        self,
        root: Path,
        config_path: Path,
        out_dir: Path,
        study: str,
        manifest_name: str = "run_manifest.json",
    ):
        self.root = Path(root)
        self.config_path = Path(config_path)
        self.out_dir = Path(out_dir)
        self.study = study
        # Two analyses writing into one result directory must not overwrite each
        # other's manifest; each names its own.
        self.manifest_name = manifest_name
        self.started = datetime.now(timezone.utc)
        # Captured BEFORE the run writes anything. Capturing at write() time made every
        # run look dirty because it had just generated its own outputs, which destroys
        # the only signal that matters: was the code clean when the run started?
        self.git_at_start = git_state(self.root)
        self.inputs: Dict[str, Dict[str, Any]] = {}
        self.outputs: Dict[str, Dict[str, Any]] = {}
        self.seeds: Dict[str, Any] = {}
        self.counts: Dict[str, Any] = {}
        self.failures: Dict[str, Any] = {"failure_count": 0, "failures": []}
        self.extra: Dict[str, Any] = {}

    def record_input(self, label: str, path: Path) -> None:
        path = Path(path)
        self.inputs[label] = {
            "path": path.relative_to(self.root).as_posix()
            if path.is_absolute() and self.root in path.parents
            else str(path),
            "sha256": sha256_file(path),
            "bytes": path.stat().st_size,
        }

    def record_input_set(self, label: str, paths: Iterable[Path]) -> None:
        paths = list(paths)
        self.inputs[label] = {
            "n_files": len(paths),
            "sha256_of_set": sha256_of_files(paths),
        }

    def record_output(self, label: str, path: Path) -> None:
        """Register a file this run produced. Hashed at write() time, so the manifest
        pins the outputs as well as the inputs."""
        self.outputs[label] = {"path": str(path)}

    def record_seeds(self, **seeds: Any) -> None:
        self.seeds.update(seeds)

    def record_counts(self, **counts: Any) -> None:
        self.counts.update(counts)

    def record_failure(self, description: str) -> None:
        self.failures["failure_count"] += 1
        self.failures["failures"].append(description)

    def write(self, **extra: Any) -> Path:
        self.extra.update(extra)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        stem = self.manifest_name.replace("_manifest.json", "").replace("run_manifest", "run")
        stem = stem.replace(".json", "")
        config_copy = self.out_dir / f"config.{stem}.{self.config_path.name}"
        shutil.copyfile(self.config_path, config_copy)
        ended = datetime.now(timezone.utc)

        outputs = {}
        for label, entry in self.outputs.items():
            path = Path(entry["path"])
            if not path.exists():
                outputs[label] = {**entry, "missing": True}
                continue
            outputs[label] = {
                "path": path.relative_to(self.root).as_posix()
                if path.is_absolute() and self.root in path.parents else str(path),
                "sha256": sha256_file(path),
                "bytes": path.stat().st_size,
            }
        outputs["_config_copy"] = {
            "path": config_copy.relative_to(self.root).as_posix(),
            "sha256": sha256_file(config_copy),
            "bytes": config_copy.stat().st_size,
        }

        git_end = git_state(self.root)
        generated = {
            e["path"] for e in outputs.values() if "path" in e
        } | {config_copy.relative_to(self.root).as_posix()}
        before = set(self.git_at_start["dirty_paths"])
        after = set(git_end["dirty_paths"])

        def explained(path: str) -> bool:
            # git reports an untracked directory collapsed to "dir/", so a run that
            # created results/x/stats/ shows that directory rather than its files.
            if path in generated:
                return True
            return path.endswith("/") and any(g.startswith(path) for g in generated)

        # A path dirty at the end but not at the start, and not attributable to this
        # run's own outputs, is an unexplained side effect and worth surfacing.
        unexplained = sorted(p for p in (after - before) if not explained(p))

        manifest = {
            "study": self.study,
            "config": {
                "path": self.config_path.relative_to(self.root).as_posix(),
                "sha256": sha256_file(self.config_path),
                "copy_in_result_dir": config_copy.name,
            },
            "git": {
                **self.git_at_start,
                "captured": "before the run wrote any output",
                "clean_at_start": self.git_at_start["worktree_clean"],
                "preexisting_dirty_paths": self.git_at_start["dirty_paths"],
                "paths_dirtied_by_this_run_outside_its_outputs": unexplained,
            },
            "outputs": outputs,
            "environment": {
                "platform": platform.platform(),
                "dependencies": dependency_versions(),
            },
            "inputs": self.inputs,
            "seeds": self.seeds,
            "timing": {
                "started_utc": self.started.isoformat(),
                "ended_utc": ended.isoformat(),
                "duration_seconds": round((ended - self.started).total_seconds(), 3),
            },
            "counts": self.counts,
            **self.failures,
            **self.extra,
        }
        path = self.out_dir / self.manifest_name
        path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        return path
