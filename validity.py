"""Track usable and unknown pixels on an aligned Sentinel-2 grid."""

from dataclasses import dataclass

import numpy as np

from run_manifest import UNUSABLE_SCL_CLASSES

CLOUD_AND_SHADOW_CLASSES = (3, 8, 9, 10)


def _boolean_mask(values, name):
    mask = np.asarray(values)
    if mask.ndim != 2 or mask.dtype != np.bool_ or np.ma.is_masked(values):
        raise ValueError(f"{name} must be a two-dimensional boolean mask")
    return mask


def _axis_buffer(mask, radius, axis):
    """Mark positions within radius of a true pixel along one axis."""
    lines = np.moveaxis(mask, axis, -1)
    size = lines.shape[-1]
    if size <= 1:
        return mask
    radius = min(radius, size - 1)
    counts = np.empty((*lines.shape[:-1], size + 1), dtype=np.int64)
    counts[..., 0] = 0
    np.cumsum(lines, axis=-1, dtype=np.int64, out=counts[..., 1:])
    positions = np.arange(size)
    starts = np.maximum(positions - radius, 0)
    ends = np.minimum(positions + radius + 1, size)
    return np.moveaxis(counts[..., ends] > counts[..., starts], -1, axis)


def allowed_scl_pixels(scl, classes):
    """Test the SCL allowlist while excluding unusable classes and missing pixels."""
    scl = np.ma.asarray(scl)
    allowed = sorted(set(classes) - UNUSABLE_SCL_CLASSES)
    return ~np.ma.getmaskarray(scl) & np.isin(scl.data, allowed)


def valid_pixels(aoi, reflectance, scl, scl_valid_classes, cloud_buffer_pixels=0):
    """Return the valid pixels for one acquisition.

    The cloud/shadow buffer uses Chebyshev distance (a square of neighboring
    pixels), without wrapping across edges. Any cloud/shadow in the supplied
    grid can seed the buffer, including pixels outside the AOI polygon.
    """
    aoi = _boolean_mask(aoi, "aoi")
    reflectance = np.ma.asarray(reflectance)
    scl = np.ma.asarray(scl)
    if reflectance.ndim != 3 or not reflectance.shape[0] or reflectance.shape[1:] != aoi.shape:
        raise ValueError("reflectance must have shape (bands, height, width) matching the AOI")
    if scl.shape != aoi.shape:
        raise ValueError("scl must have the same shape as the AOI")
    if reflectance.dtype.kind not in "iuf" or scl.dtype.kind not in "iuf":
        raise ValueError("reflectance and scl must contain real numbers")
    if (
        isinstance(cloud_buffer_pixels, (bool, np.bool_))
        or not isinstance(cloud_buffer_pixels, (int, np.integer))
        or cloud_buffer_pixels < 0
    ):
        raise ValueError("cloud_buffer_pixels must be a non-negative integer")
    try:
        codes = tuple(scl_valid_classes)
    except TypeError as exc:
        raise ValueError("scl_valid_classes must be a collection of SCL codes") from exc
    if any(
        isinstance(code, (bool, np.bool_))
        or not isinstance(code, (int, np.integer))
        or not 0 <= code <= 11
        for code in codes
    ):
        raise ValueError("scl_valid_classes must contain integer codes between 0 and 11")

    spectral_valid = np.all(np.ma.filled(np.isfinite(reflectance), False), axis=0)
    valid = aoi & spectral_valid & allowed_scl_pixels(scl, codes)
    if cloud_buffer_pixels:
        obscured = ~np.ma.getmaskarray(scl) & np.isin(scl.data, CLOUD_AND_SHADOW_CLASSES)
        radius = int(cloud_buffer_pixels)
        buffer = _axis_buffer(_axis_buffer(obscured, radius, 0), radius, 1)
        valid &= ~buffer
    return valid


@dataclass(frozen=True)
class ValidityComparison:
    """Mutually exclusive comparable and unknown masks inside the AOI."""

    comparable: np.ndarray
    unknown: np.ndarray

    @property
    def comparable_count(self):
        return int(np.count_nonzero(self.comparable))

    @property
    def aoi_count(self):
        return self.comparable_count + int(np.count_nonzero(self.unknown))

    @property
    def coverage_fraction(self):
        total = self.aoi_count
        return self.comparable_count / total if total else None


def compare_validity(aoi, earlier_valid, later_valid):
    """Combine aligned per-date validity masks and keep outside-AOI separate."""
    aoi = _boolean_mask(aoi, "aoi")
    earlier_valid = _boolean_mask(earlier_valid, "earlier_valid")
    later_valid = _boolean_mask(later_valid, "later_valid")
    if earlier_valid.shape != aoi.shape or later_valid.shape != aoi.shape:
        raise ValueError("both date masks must have the same shape as the AOI")
    comparable = aoi & earlier_valid & later_valid
    return ValidityComparison(comparable=comparable, unknown=aoi & ~comparable)
