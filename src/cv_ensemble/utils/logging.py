"""Structured logging that writes to a file, not just stdout -- with a
3-tier console verbosity (minimal / normal / full) on top.

This directly fixes the problem found in original_notebook.ipynb: the notebook's
print() output had been cleared before it was shared, so training clearly
happened (leftover ipywidgets progress-bar metadata proved it) but none of
the actual numbers survived. Every script in this package should call
get_logger() once at start-up so that a plain-text record of the run
always exists on disk under outputs/runs/<run_name>/logs/, independent of
whatever happens to a notebook's cell outputs later. The FILE handler
always records everything (DEBUG and up) regardless of console verbosity,
so "minimal" on screen never means losing detail on disk.

Verbosity tiers (console only):
    "minimal" -- headline numbers only (run/fold start-end, best score per
                 fold, CV summary, final numbers per evaluation stage).
    "normal"  -- (default) minimal + per-condition summary lines (each OOD
                 condition, each cross-plane source block, early-stopping
                 notice, improved-epoch lines).
    "full"    -- normal + every epoch (even non-improving), every
                 rejection-curve row, every cross-plane fold-x-target cell,
                 and live tqdm progress bars.

A custom ESSENTIAL level (25, between INFO=20 and WARNING=30) is what
"minimal" is built on: call `logger.essential(...)` for a line that must
survive even in minimal mode.
"""
from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

ESSENTIAL = 25
logging.addLevelName(ESSENTIAL, "ESSENTIAL")


def _essential(self: logging.Logger, message, *args, **kwargs):
    if self.isEnabledFor(ESSENTIAL):
        self._log(ESSENTIAL, message, args, **kwargs)


# Attach once at import time so every logging.Logger instance gets it,
# including ones created before/after this module is imported.
if not hasattr(logging.Logger, "essential"):
    logging.Logger.essential = _essential

_VERBOSITY_TO_LEVEL = {
    "minimal": ESSENTIAL,
    "normal": logging.INFO,
    "full": logging.DEBUG,
}


def get_logger(
    name: str, log_dir: str | os.PathLike | None = None,
    filename: str = "run.log", verbosity: str = "normal",
) -> logging.Logger:
    """Create (or fetch) a logger that writes to both stdout and a file.

    Parameters
    ----------
    name:
        Logger name, typically the calling module (__name__) or a run id.
    log_dir:
        Directory the log file is written into. Created if missing.
        If None, only a stdout handler is attached.
    filename:
        Log file name within log_dir.
    verbosity:
        "minimal" | "normal" | "full" -- console output detail (see module
        docstring). The FILE handler is always full detail regardless.
        Stored on the returned logger as `.verbosity` so downstream code
        (e.g. training.engine's tqdm progress bars) can check it without
        needing it threaded through every function signature.
    """
    if verbosity not in _VERBOSITY_TO_LEVEL:
        raise ValueError(f"verbosity must be one of {list(_VERBOSITY_TO_LEVEL)}, got {verbosity!r}")

    logger = logging.getLogger(name)
    logger.verbosity = verbosity

    # Logger's own level stays at DEBUG (the lowest) so it never filters
    # anything itself -- each HANDLER's own level does the real filtering,
    # which is what lets the console and file handlers differ.
    logger.setLevel(logging.DEBUG)

    if logger.handlers:
        # Already set up (e.g. re-running a notebook cell) -- just update
        # the console handler's level to match the (possibly new) verbosity.
        for handler in logger.handlers:
            if isinstance(handler, logging.StreamHandler) and not isinstance(handler, logging.FileHandler):
                handler.setLevel(_VERBOSITY_TO_LEVEL[verbosity])
        return logger

    fmt = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-9s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(fmt)
    stream_handler.setLevel(_VERBOSITY_TO_LEVEL[verbosity])
    logger.addHandler(stream_handler)

    if log_dir is not None:
        log_dir = Path(log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_dir / filename, encoding="utf-8")
        file_handler.setFormatter(fmt)
        file_handler.setLevel(logging.DEBUG)  # file always gets everything
        logger.addHandler(file_handler)

    logger.propagate = False
    return logger


def log_at(logger: logging.Logger | None, level: str, msg: str) -> None:
    """Null-safe leveled logging: `log_at(logger, "essential", "...")`.

    Every evaluation/training module accepts `logger=None` for standalone/
    test use (falling back to plain `print`, unconditionally -- there is
    no verbosity concept without a real logger). `level` must be one of
    "essential", "info", "debug", "warning".
    """
    if logger is None:
        print(msg)
        return
    getattr(logger, level)(msg)
