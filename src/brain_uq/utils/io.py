"""Atomic I/O helpers and memory-frugal chunked PredictionArchive storage."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import pandas as pd


def _json_default(obj: Any) -> Any:
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        val = float(obj)
        return None if np.isnan(val) else val
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def atomic_write_json(obj: dict[str, Any] | list[Any], path: Path | str) -> Path:
    """Atomically serialize JSON to disk via a PID-unique temporary sibling file."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f"{out.name}.{os.getpid()}.tmp")
    text = json.dumps(obj, indent=2, ensure_ascii=False, default=_json_default)
    tmp.write_text(text + "\n", encoding="utf-8")
    os.replace(tmp, out)
    return out


def atomic_write_csv(df: pd.DataFrame, path: Path | str) -> Path:
    """Atomically write a DataFrame to CSV via a PID-unique temporary sibling file."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f"{out.name}.{os.getpid()}.tmp")
    df.to_csv(tmp, index=False, encoding="utf-8")
    os.replace(tmp, out)
    return out


@dataclass
class PredictionChunk:
    """A single RAM-bounded slice of a PredictionArchive converted to float32."""

    start: int
    end: int
    sample_uids: np.ndarray            # (B,) str
    targets: np.ndarray                # (B, H, W) uint8 {0, 1}
    member_probs: np.ndarray           # (M, B, H, W) float32 foreground p_1^(m)
    member_logits: np.ndarray | None   # (M, B, 2, H, W) float32 or None
    member_strength: np.ndarray | None # (M, B, H, W) float32 or None


class PredictionArchive:
    """Standardized compressed float16 per-member prediction archive (.npz).

    Schema:
      - sample_uids:     (N,) unicode string
      - targets:         (N, H, W) uint8 {0, 1}
      - member_probs:    (M, N, H, W) float16 foreground probability p_1^(m)
      - member_logits:   (M, N, 2, H, W) float16 (optional; required for Softmax TS)
      - member_strength: (M, N, H, W) float16 (optional; required for EDL S^(m) >= 2)
      - meta_json:       scalar unicode JSON string
    """

    @staticmethod
    def save(
        path: Path | str,
        sample_uids: list[str] | np.ndarray,
        targets: np.ndarray,
        member_probs: np.ndarray,
        meta: dict[str, Any],
        member_logits: np.ndarray | None = None,
        member_strength: np.ndarray | None = None,
        compressed: bool = True,
    ) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)

        uids_arr = np.asarray(sample_uids, dtype="<U128")
        targets_u8 = np.asarray(targets, dtype=np.uint8)
        probs_f16 = np.asarray(member_probs, dtype=np.float16)

        if probs_f16.ndim != 4:
            raise ValueError(f"member_probs must be (M, N, H, W), got {probs_f16.shape}")
        if targets_u8.ndim != 3 or targets_u8.shape[0] != probs_f16.shape[1]:
            raise ValueError(
                f"targets shape {targets_u8.shape} does not match member_probs {probs_f16.shape}"
            )
        if len(uids_arr) != probs_f16.shape[1]:
            raise ValueError("sample_uids length does not match N")

        full_meta = {
            **meta,
            "M": int(probs_f16.shape[0]),
            "N": int(probs_f16.shape[1]),
            "H": int(probs_f16.shape[2]),
            "W": int(probs_f16.shape[3]),
            "has_logits": member_logits is not None,
            "has_strength": member_strength is not None,
        }

        payload: dict[str, Any] = {
            "sample_uids": uids_arr,
            "targets": targets_u8,
            "member_probs": probs_f16,
            "meta_json": np.array(json.dumps(full_meta, default=_json_default)),
        }
        if member_logits is not None:
            logits_f16 = np.asarray(member_logits, dtype=np.float16)
            if logits_f16.ndim != 5 or logits_f16.shape[:2] != probs_f16.shape[:2]:
                raise ValueError(f"Invalid member_logits shape: {logits_f16.shape}")
            payload["member_logits"] = logits_f16
        if member_strength is not None:
            strength_f16 = np.asarray(member_strength, dtype=np.float16)
            if strength_f16.shape != probs_f16.shape:
                raise ValueError(f"Invalid member_strength shape: {strength_f16.shape}")
            payload["member_strength"] = strength_f16

        # Note: numpy appends .npz automatically if suffix != .npz, so use PID-unique .tmp.npz
        tmp = out.with_name(f"{out.stem}.{os.getpid()}.tmp.npz")
        saver = np.savez_compressed if compressed else np.savez
        saver(tmp, **payload)
        os.replace(tmp, out)
        return out

    @staticmethod
    def load_meta(path: Path | str) -> dict[str, Any]:
        with np.load(path, allow_pickle=False) as z:
            return json.loads(str(z["meta_json"].item()))

    @staticmethod
    def iter_chunks(
        path: Path | str,
        chunk_size: int = 32,
        load_logits: bool = False,
        load_strength: bool = True,
    ) -> Iterator[PredictionChunk]:
        """Yield RAM-bounded chunks of up to `chunk_size` images in float32."""
        with np.load(path, allow_pickle=False) as z:
            uids = z["sample_uids"]
            targets = z["targets"]
            probs = z["member_probs"]
            logits = z["member_logits"] if (load_logits and "member_logits" in z.files) else None
            strength = (
                z["member_strength"] if (load_strength and "member_strength" in z.files) else None
            )
            n = len(uids)
            for start in range(0, n, chunk_size):
                end = min(start + chunk_size, n)
                yield PredictionChunk(
                    start=start,
                    end=end,
                    sample_uids=uids[start:end].astype(str),
                    targets=targets[start:end].astype(np.uint8),
                    member_probs=probs[:, start:end].astype(np.float32),
                    member_logits=(
                        logits[:, start:end].astype(np.float32) if logits is not None else None
                    ),
                    member_strength=(
                        strength[:, start:end].astype(np.float32) if strength is not None else None
                    ),
                )
