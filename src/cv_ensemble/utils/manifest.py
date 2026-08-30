"""Run manifests: the single source of truth that manuscript tables are
generated from (refactor plan §6), and the place where auto-checks like the
patient-level-leakage disclosure (refactor plan §4.2 / §7) get recorded.

Every training/evaluation script should call `write_manifest()` at the end
of a run so that:
  1. The exact config used (not what someone remembers typing) is saved
     next to the results.
  2. `scripts/generate_report_tables.py` has one canonical JSON per run to
     read from -- no more hand-typed numbers drifting from the code
     (this is what caused the KL-anneal 10-vs-50-epoch and patience
     10-vs-15 mismatches found in the original manuscript draft).
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _git_commit_hash() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=5, check=True,
        )
        return out.stdout.strip()
    except Exception:
        # Not fatal -- repo may not be a git checkout yet, or git may be
        # unavailable. Manifest is still useful without the commit hash.
        return None


def _config_hash(config: dict) -> str:
    payload = json.dumps(config, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:12]


def write_manifest(
    run_dir: str | Path,
    config: dict[str, Any],
    results: dict[str, Any] | None = None,
    extra: dict[str, Any] | None = None,
    filename: str = "manifest.json",
) -> Path:
    """Write a JSON manifest capturing config + results + provenance.

    Parameters
    ----------
    run_dir:
        Directory the manifest is written into (created if missing).
    config:
        The fully-resolved config dict actually used for this run.
    results:
        Any results to embed (metrics, table data, etc). Optional --
        training and evaluation manifests can be written separately and
        later merged by `scripts/generate_report_tables.py`.
    extra:
        Anything else worth recording (e.g. leakage-check output from
        `data.splits.check_potential_leakage`).
    """
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    manifest = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": _git_commit_hash(),
        "config_hash": _config_hash(config),
        "config": config,
        "results": results or {},
        "extra": extra or {},
    }

    path = run_dir / filename
    with open(path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, default=str)

    return path


def load_manifest(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
