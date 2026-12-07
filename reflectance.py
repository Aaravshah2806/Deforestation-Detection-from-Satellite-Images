"""Calibrate Sentinel-2 L2A bands and normalize them for a checkpoint."""

import numpy as np


def _real_array(values, name):
    array = np.ma.asarray(values)
    if array.dtype.kind not in "iuf":
        raise ValueError(f"{name} must contain real numbers")
    return array


def _finite_parameters(values, name):
    array = _real_array(values, name)
    with np.errstate(over="ignore"):
        converted = array.astype(np.float64).filled(np.nan)
    if not np.all(np.isfinite(converted)):
        raise ValueError(f"{name} must contain finite numbers")
    return converted


def _pixels_with_nodata(values):
    with np.errstate(over="ignore"):
        array = values.astype(np.float64).filled(np.nan)
    return np.where(np.isfinite(array), array, np.nan)


def _as_float32(values, valid, operation):
    with np.errstate(over="ignore"):
        converted = values.astype(np.float32)
    if np.any(valid & ~np.isfinite(converted)):
        raise ValueError(f"{operation} produced a value outside the finite float32 range")
    return converted


def to_reflectance(values, scale, offset):
    """Apply `raw * scale + offset` and return a 2D float32 reflectance band.

    Masked pixels and non-finite source values become NaN. The caller supplies
    the provider's calibration for this acquisition and band.
    """
    band = _real_array(values, "Band pixels")
    if band.ndim != 2:
        raise ValueError("Band pixels must be a 2D array")
    scale = _finite_parameters(scale, "Scale")
    offset = _finite_parameters(offset, "Offset")
    if scale.ndim != 0 or offset.ndim != 0:
        raise ValueError("Scale and offset must be scalars")
    if scale <= 0:
        raise ValueError("Scale must be positive")

    pixels = _pixels_with_nodata(band)
    with np.errstate(over="ignore", invalid="ignore"):
        calibrated = pixels * scale + offset
    return _as_float32(calibrated, np.isfinite(pixels), "Reflectance calibration")


def normalize_bands(reflectance, mean, std):
    """Apply `(reflectance - mean) / std` in checkpoint channel order.

    The aligned stack has shape (channels, height, width) and the output is
    float32 with NaN retained for nodata. This does not fit normalization.
    """
    bands = _real_array(reflectance, "Reflectance")
    if bands.ndim != 3 or bands.shape[0] == 0:
        raise ValueError("Reflectance must have shape (channels, height, width)")
    mean = _finite_parameters(mean, "Mean")
    std = _finite_parameters(std, "Standard deviation")
    if mean.shape != (bands.shape[0],) or std.shape != (bands.shape[0],):
        raise ValueError("Mean and standard deviation require one value per channel")
    if np.any(std <= 0):
        raise ValueError("Standard deviation values must be positive")

    pixels = _pixels_with_nodata(bands)
    with np.errstate(over="ignore", invalid="ignore"):
        normalized = (pixels - mean[:, None, None]) / std[:, None, None]
    return _as_float32(normalized, np.isfinite(pixels), "Band normalization")
