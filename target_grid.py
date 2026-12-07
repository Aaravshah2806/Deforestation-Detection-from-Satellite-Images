"""Align raster bands to the common analysis grid from the run manifest."""

from dataclasses import dataclass
from sys import float_info

import numpy as np
from rasterio import Affine
from rasterio.crs import CRS
from rasterio.enums import Resampling
from rasterio.errors import CRSError
from rasterio.features import bounds, geometry_mask
from rasterio.transform import array_bounds
from rasterio.warp import reproject, transform_geom


CONTINUOUS_RESAMPLING = {
    method.name: method
    for method in (Resampling.nearest, Resampling.bilinear, Resampling.cubic, Resampling.average)
}


def finite_number(value):
    return type(value) in (int, float) and -float_info.max <= value <= float_info.max


@dataclass(frozen=True)
class TargetGrid:
    crs: CRS
    transform: Affine
    width: int
    height: int

    @classmethod
    def from_manifest(cls, grid):
        """Read the target CRS, affine coefficients, and raster dimensions."""
        try:
            crs = CRS.from_user_input(grid["crs"])
            coefficients = grid["transform"]
            width, height = grid["width"], grid["height"]
        except (TypeError, KeyError, ValueError, CRSError) as error:
            raise ValueError("Target grid requires a valid CRS, transform, width, and height") from error

        if (not isinstance(coefficients, (list, tuple)) or len(coefficients) != 6
                or not all(finite_number(value) for value in coefficients)):
            raise ValueError("Target grid transform requires six finite affine coefficients")
        if any(type(size) is not int or size <= 0 for size in (width, height)):
            raise ValueError("Target grid width and height must be positive integers")
        transform = Affine(*coefficients)
        if transform.a <= 0 or transform.e >= 0 or transform.b != 0 or transform.d != 0:
            raise ValueError("Target grid must be north-up and non-rotated")
        target = cls(crs, transform, width, height)
        if "pixel_size" in grid:
            declared = grid["pixel_size"]
            if (not isinstance(declared, (list, tuple))
                    or not all(finite_number(value) for value in declared)
                    or tuple(declared) != target.resolution):
                raise ValueError("Target grid pixel_size does not match its affine transform")
        return target

    @property
    def shape(self):
        return self.height, self.width

    @property
    def resolution(self):
        return abs(self.transform.a), abs(self.transform.e)

    def assert_matches(self, raster):
        """Raise on any mismatch with another TargetGrid or Rasterio dataset."""
        if (self.crs != raster.crs or self.transform != raster.transform
                or self.width != raster.width or self.height != raster.height):
            raise ValueError("Raster grid does not match target CRS, affine transform, or dimensions")

    def aoi_mask(self, geometry):
        """Rasterize a validated WGS 84 GeoJSON polygon with the pixel-center rule."""
        projected = transform_geom("EPSG:4326", self.crs, geometry)
        left, bottom, right, top = bounds(projected)
        grid_left, grid_bottom, grid_right, grid_top = array_bounds(
            self.height, self.width, self.transform,
        )
        # Allow only floating point round-off near the grid edge.
        x_tolerance, y_tolerance = (size * 1e-6 for size in self.resolution)
        if (left < grid_left - x_tolerance or right > grid_right + x_tolerance
                or bottom < grid_bottom - y_tolerance or top > grid_top + y_tolerance):
            raise ValueError("The target grid must contain the entire AOI")
        return geometry_mask(
            [projected],
            out_shape=self.shape,
            transform=self.transform,
            all_touched=False,
            invert=True,
        )

    def align(self, array, *, src_transform, src_crs, categorical=False, resampling="bilinear"):
        """Warp one band and return float32 pixels with NaN for missing coverage."""
        if src_crs is None or not isinstance(src_transform, Affine):
            raise ValueError("Source band requires a CRS and an Affine transform")
        band = np.ma.asarray(array, dtype=np.float32)
        if band.ndim != 2 or not band.size:
            raise ValueError("Source band must be a non-empty two-dimensional array")
        values = band.filled(np.nan)
        values = np.where(np.isfinite(values), values, np.nan)
        if categorical:
            method = Resampling.nearest
        else:
            try:
                method = CONTINUOUS_RESAMPLING[resampling]
            except (KeyError, TypeError) as error:
                raise ValueError("Unsupported continuous-band resampling method") from error
        output = np.full(self.shape, np.nan, dtype=np.float32)
        reproject(
            values,
            output,
            src_transform=src_transform,
            src_crs=src_crs,
            src_nodata=np.nan,
            dst_transform=self.transform,
            dst_crs=self.crs,
            dst_nodata=np.nan,
            resampling=method,
        )
        return output
