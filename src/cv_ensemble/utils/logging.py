"""Structured logging that writes to a file, not just stdout.

This directly fixes the problem found in original_notebook.ipynb: the notebook's
print() output had been cleared before it was shared, so training clearly
happened (leftover ipywidgets progress-bar metadata proved it) but none of
the actual numbers survived. Every script in this package should call
get_logger() once at start-up so that a plain-text record of the run
always exists on disk under outputs/runs/<run_name>/logs/, independent of
whatever happens to a notebook's cell outputs later.
"""
from __future__ import annotations

import logging
import os
import sys
from pathlib import Path


def get_logger(name: str, log_dir: str | os.PathLike | None = None,
                filename: str = "run.log") -> logging.Logger:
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
    """
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)

    # Avoid duplicate handlers if get_logger() is called more than once
    # with the same name (e.g. re-running a cell in an interactive session).
    if logger.handlers:
        return logger

    fmt = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(fmt)
    logger.addHandler(stream_handler)

    if log_dir is not None:
        log_dir = Path(log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_dir / filename, encoding="utf-8")
        file_handler.setFormatter(fmt)
        logger.addHandler(file_handler)

    logger.propagate = False
    return logger
