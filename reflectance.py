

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





    band = _real_array(values, "Band pixels")
    if band.ndim != 2:
        raise ValueError("Band pixels must be a 2D array")
    scale = _finite_parameters(scale, "Scale")
    offset = _finite_parameters(offset, "Offset")