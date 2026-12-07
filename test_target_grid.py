import unittest
from dataclasses import replace

import numpy as np
from rasterio import Affine
from rasterio.crs import CRS
from rasterio.warp import transform_bounds

from target_grid import TargetGrid


class TargetGridTests(unittest.TestCase):
    def setUp(self):
        self.definition = {
            "crs": "EPSG:32643",
            "transform": [10, 0, 400000, 0, -10, 2200000],
            "width": 4,
            "height": 4,
            "pixel_size": [10, 10],
        }
        self.grid = TargetGrid.from_manifest(self.definition)

    def test_exact_grid_comparison(self):
        self.assertEqual(self.grid.shape, (4, 4))
        self.assertEqual(self.grid.resolution, (10, 10))
        self.grid.assert_matches(TargetGrid.from_manifest(self.definition))
        changes = (
            replace(self.grid, crs=CRS.from_epsg(32644)),
            replace(self.grid, transform=Affine(10, 0, 400005, 0, -10, 2200000)),
            replace(self.grid, transform=Affine(20, 0, 400000, 0, -20, 2200000)),
            replace(self.grid, width=5),
            replace(self.grid, height=5),
        )
        for other in changes:
            with self.subTest(other=other), self.assertRaisesRegex(ValueError, "does not match"):
                self.grid.assert_matches(other)

    def test_manifest_pixel_size_and_grid_shape_are_validated(self):
        for change in (
            {"pixel_size": [20, 10]},
            {"width": True},
            {"transform": [10, 1, 400000, 0, -10, 2200000]},
            {"transform": [10, 0, float("inf"), 0, -10, 2200000]},
            {"transform": [10, 0, 10 ** 500, 0, -10, 2200000]},
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                TargetGrid.from_manifest(self.definition | change)

    def test_area_is_reprojected_and_includes_centers_but_not_holes(self):
        def ring(bounds):
            left, bottom, right, top = transform_bounds(self.grid.crs, "EPSG:4326", *bounds)
            return [[left, bottom], [right, bottom], [right, top], [left, top], [left, bottom]]

        geometry = {
            "type": "Polygon",
            "coordinates": [
                ring((400002, 2199962, 400033, 2199999)),
                ring((400012, 2199972, 400028, 2199988)),
            ],
        }
        expected = np.array([
            [True, True, True, False],
            [True, False, False, False],
            [True, False, False, False],
            [True, True, True, False],
        ])
        np.testing.assert_array_equal(self.grid.aoi_mask(geometry), expected)

    def test_align_nearest_for_categorical_and_missing_source_coverage(self):
        src_transform = Affine(20, 0, 400000, 0, -20, 2200000)
        array = np.ma.array([[4, 8], [6, 10]], mask=[[False, True], [False, False]])
        output = self.grid.align(
            array, src_transform=src_transform, src_crs=self.grid.crs, categorical=True, resampling="cubic"
        )
        np.testing.assert_array_equal(output, [
            [4, 4, np.nan, np.nan],
            [4, 4, np.nan, np.nan],
            [6, 6, 10, 10],
            [6, 6, 10, 10],
        ])

    def test_align_bilinear_ignores_missing_values(self):
        src_transform = Affine(20, 0, 400000, 0, -20, 2200000)
        array = np.ma.array([[2, 1e20], [2, 2]], mask=[[False, True], [False, False]])
        output = self.grid.align(array, src_transform=src_transform, src_crs=self.grid.crs)
        self.assertTrue(np.isnan(output[0, 3]))
        np.testing.assert_allclose(output[np.isfinite(output)], 2)

    def test_align_interpolates_continuous_and_clips_to_target_extent(self):
        array = np.array([[0, 4], [0, 4]], dtype=np.float32)
        output = self.grid.align(
            array, src_transform=Affine(20, 0, 400000, 0, -20, 2200000), src_crs=self.grid.crs
        )
        self.assertEqual(output.shape, self.grid.shape)
        np.testing.assert_array_equal(output[1], [0, 1, 3, 4])

        shifted = self.grid.align(
            array, src_transform=Affine(10, 0, 400020, 0, -10, 2200000), src_crs=self.grid.crs
        )
        self.assertTrue(np.isnan(shifted[:, :2]).all())
        np.testing.assert_array_equal(shifted[:2, 2:], array)

    def test_align_reprojects_from_a_different_crs(self):
        src = TargetGrid.from_manifest({
            "crs": "EPSG:4326",
            "transform": [0.001, 0, 74, 0, -0.001, 20],
            "width": 4,
            "height": 4,
        })
        left, bottom, right, top = transform_bounds(src.crs, "EPSG:32643", 74, 19.996, 74.004, 20)
        grid = TargetGrid.from_manifest({
            "crs": "EPSG:32643",
            "transform": [(right - left) / 4, 0, left, 0, -(top - bottom) / 4, top],
            "width": 4,
            "height": 4,
        })
        array = np.arange(16).reshape(src.shape)
        output = grid.align(array, src_transform=src.transform, src_crs=src.crs, categorical=True)
        np.testing.assert_array_equal(output, array)

    def test_align_requires_georeferencing(self):
        for source_transform, crs in ((None, self.grid.crs), (self.grid.transform, None)):
            with self.subTest(transform=source_transform, crs=crs):
                with self.assertRaisesRegex(ValueError, "CRS and an Affine"):
                    self.grid.align(np.zeros((2, 2)), src_transform=source_transform, src_crs=crs)


if __name__ == "__main__":
    unittest.main()
