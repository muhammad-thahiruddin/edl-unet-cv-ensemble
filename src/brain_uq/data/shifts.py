"""Deterministic corruption and realistic MRI artifact shifts (R15).

Includes:
  - Additive Gaussian noise on [0, 255] intensity scale (sigma_frac in {0.05, 0.10, 0.20, 0.50})
  - TorchIO MRI physics artifacts (BiasField, Motion, Ghosting, Spike x 3 severity levels)
  - Contrast gamma shift & resolution downsampling
"""
from __future__ import annotations

import hashlib
from typing import Callable, Literal

import cv2
import numpy as np

Severity = Literal["mild", "moderate", "severe"]
ArtifactType = Literal["bias_field", "motion", "ghosting", "spike"]

TORCHIO_SEVERITY_PARAMS: dict[ArtifactType, dict[Severity, dict[str, float | int]]] = {
    "bias_field": {
        "mild": {"coefficients": 0.3, "order": 3},
        "moderate": {"coefficients": 0.6, "order": 3},
        "severe": {"coefficients": 1.0, "order": 3},
    },
    "motion": {
        "mild": {"degrees": 3.0, "translation": 3.0, "num_transforms": 2},
        "moderate": {"degrees": 7.0, "translation": 7.0, "num_transforms": 2},
        "severe": {"degrees": 12.0, "translation": 12.0, "num_transforms": 2},
    },
    "ghosting": {
        "mild": {"num_ghosts": 2, "intensity": 0.4},
        "moderate": {"num_ghosts": 4, "intensity": 0.8},
        "severe": {"num_ghosts": 6, "intensity": 1.2},
    },
    "spike": {
        "mild": {"num_spikes": 1, "intensity": 0.8},
        "moderate": {"num_spikes": 2, "intensity": 1.5},
        "severe": {"num_spikes": 4, "intensity": 2.5},
    },
}


def deterministic_shift_seed(sample_uid: str, shift_name: str, base_seed: int = 42) -> int:
    payload = f"{base_seed}:{shift_name}:{sample_uid}".encode("utf-8")
    return int(hashlib.sha256(payload).hexdigest()[:8], 16) % (2**31 - 1)


def apply_gaussian_noise(
    img_uint8: np.ndarray,
    sigma_frac: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Add zero-mean Gaussian noise with std = sigma_frac * 255 on the [0, 255] scale (R15)."""
    sigma = float(sigma_frac) * 255.0
    noisy = img_uint8.astype(np.float32) + rng.normal(0.0, sigma, size=img_uint8.shape).astype(
        np.float32
    )
    return np.clip(np.round(noisy), 0, 255).astype(np.uint8)


def apply_contrast_gamma(img_uint8: np.ndarray, gamma: float) -> np.ndarray:
    """Apply power-law contrast shift I_out = 255 * (I / 255)^gamma."""
    x = np.clip(img_uint8.astype(np.float32) / 255.0, 0.0, 1.0)
    out = np.power(x, float(gamma)) * 255.0
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def apply_resolution_downsample(img_uint8: np.ndarray, factor: int) -> np.ndarray:
    """Simulate lower spatial resolution via INTER_AREA downsample followed by INTER_LINEAR upsample."""
    h, w = img_uint8.shape
    low_h = max(8, h // int(factor))
    low_w = max(8, w // int(factor))
    small = cv2.resize(img_uint8, (low_w, low_h), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.uint8)


def _fallback_mri_artifact(
    img_uint8: np.ndarray,
    artifact: ArtifactType,
    severity: Severity,
    seed: int,
) -> np.ndarray:
    """Lightweight deterministic k-space / spatial MRI artifact fallback if torchio is absent."""
    rng = np.random.default_rng(seed)
    x = img_uint8.astype(np.float32)
    h, w = x.shape
    params = TORCHIO_SEVERITY_PARAMS[artifact][severity]

    if artifact == "bias_field":
        yy, xx = np.meshgrid(np.linspace(-1, 1, h), np.linspace(-1, 1, w), indexing="ij")
        c = float(params["coefficients"])
        field = np.exp(
            c
            * (
                rng.uniform(-1, 1) * xx
                + rng.uniform(-1, 1) * yy
                + 0.5 * rng.uniform(-1, 1) * (xx**2 - yy**2)
            )
        )
        out = x * field
    elif artifact == "ghosting":
        k = np.fft.fftshift(np.fft.fft2(x))
        step = max(2, int(params["num_ghosts"]))
        scale = max(0.05, 1.0 - 0.35 * float(params["intensity"]))
        k[::step, :] *= scale
        out = np.abs(np.fft.ifft2(np.fft.ifftshift(k)))
    elif artifact == "spike":
        k = np.fft.fftshift(np.fft.fft2(x))
        mag = float(np.abs(k).max()) * float(params["intensity"]) * 0.25
        for _ in range(int(params["num_spikes"])):
            ry = int(rng.integers(h // 6, 5 * h // 6))
            rx = int(rng.integers(w // 6, 5 * w // 6))
            k[ry, rx] += mag * np.exp(1j * rng.uniform(0, 2 * np.pi))
        out = np.abs(np.fft.ifft2(np.fft.ifftshift(k)))
    else:  # motion
        deg = float(params["degrees"])
        trans = float(params["translation"])
        angle = float(rng.uniform(-deg, deg))
        tx = float(rng.uniform(-trans, trans))
        ty = float(rng.uniform(-trans, trans))
        mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
        mat[0, 2] += tx
        mat[1, 2] += ty
        moved = cv2.warpAffine(x, mat, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
        k1 = np.fft.fftshift(np.fft.fft2(x))
        k2 = np.fft.fftshift(np.fft.fft2(moved))
        k1[h // 3 : 2 * h // 3, :] = k2[h // 3 : 2 * h // 3, :]
        out = np.abs(np.fft.ifft2(np.fft.ifftshift(k1)))
    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def apply_torchio_artifact(
    img_uint8: np.ndarray,
    artifact: ArtifactType,
    severity: Severity,
    seed: int,
    require_torchio: bool = False,
) -> np.ndarray:
    """Apply realistic MRI physics artifact via TorchIO (or deterministic fallback if optional)."""
    try:
        import torch
        import torchio as tio
    except ImportError:
        if require_torchio:
            raise ImportError("torchio is required; install via `pip install -e '.[mri]'`")
        return _fallback_mri_artifact(img_uint8, artifact, severity, seed)

    torch.manual_seed(int(seed))
    np.random.seed(int(seed) % (2**31 - 1))
    params = TORCHIO_SEVERITY_PARAMS[artifact][severity]
    # TorchIO expects (C, X, Y, Z); replicate 2D slice along Z=3 then take center slice to avoid 1-slice FFT issues
    vol = np.repeat(img_uint8.astype(np.float32)[None, :, :, None], 3, axis=3)
    img = tio.ScalarImage(tensor=torch.from_numpy(vol))

    if artifact == "bias_field":
        tfm = tio.RandomBiasField(
            coefficients=float(params["coefficients"]),
            order=int(params["order"]),
            p=1.0,
        )
    elif artifact == "motion":
        tfm = tio.RandomMotion(
            degrees=float(params["degrees"]),
            translation=float(params["translation"]),
            num_transforms=int(params["num_transforms"]),
            p=1.0,
        )
    elif artifact == "ghosting":
        tfm = tio.RandomGhosting(
            num_ghosts=int(params["num_ghosts"]),
            axes=0,
            intensity=float(params["intensity"]),
            p=1.0,
        )
    elif artifact == "spike":
        tfm = tio.RandomSpike(
            num_spikes=int(params["num_spikes"]),
            intensity=float(params["intensity"]),
            p=1.0,
        )
    else:
        raise ValueError(f"Unknown artifact: {artifact}")

    out_slice = tfm(img).data[0, :, :, 1].numpy()
    return np.clip(np.round(out_slice), 0, 255).astype(np.uint8)


def build_shift_registry(
    base_seed: int = 42,
    require_torchio: bool = False,
) -> dict[str, Callable[[np.ndarray, str], np.ndarray]]:
    """Build deterministic shift callables `(img_uint8, sample_uid) -> shifted_uint8`."""
    reg: dict[str, Callable[[np.ndarray, str], np.ndarray]] = {}

    for sigma in (0.05, 0.10, 0.20, 0.50):
        name = f"gaussian_sigma_{sigma:.2f}"

        def _make_gauss(s: float, shift_name: str):
            def _fn(im: np.ndarray, uid: str) -> np.ndarray:
                rng = np.random.default_rng(deterministic_shift_seed(uid, shift_name, base_seed))
                return apply_gaussian_noise(im, s, rng)

            return _fn

        reg[name] = _make_gauss(sigma, name)

    for art in ("bias_field", "motion", "ghosting", "spike"):
        for sev in ("mild", "moderate", "severe"):
            name = f"mri_{art}_{sev}"

            def _make_mri(a: ArtifactType, sv: Severity, shift_name: str):
                def _fn(im: np.ndarray, uid: str) -> np.ndarray:
                    sd = deterministic_shift_seed(uid, shift_name, base_seed)
                    return apply_torchio_artifact(im, a, sv, sd, require_torchio=require_torchio)

                return _fn

            reg[name] = _make_mri(art, sev, name)  # type: ignore[arg-type]

    for g in (0.5, 1.5, 2.0):
        name = f"contrast_gamma_{g:.1f}"

        def _make_gamma(gv: float):
            return lambda im, _uid: apply_contrast_gamma(im, gv)

        reg[name] = _make_gamma(g)

    for f in (2, 4):
        name = f"resolution_down_{f}x"

        def _make_res(fv: int):
            return lambda im, _uid: apply_resolution_downsample(im, fv)

        reg[name] = _make_res(f)

    return reg
