import unittest

import numpy as np

from reflectance import normalize_bands, to_reflectance


class ReflectanceTests(unittest.TestCase):
    def test_calibrates_an_integer_band_without_turning_nodata_into_reflectance(self):
        raw = np.ma.array([[0, 1000], [2000, 3000]], mask=[[True, False], [False, False]], dtype=np.uint16)
        actual = to_reflectance(raw, 0.0001, -0.15)
        self.assertEqual(actual.dtype, np.float32)
        np.testing.assert_allclose(actual, [[np.nan, -0.05], [0.05, 0.15]])

    def test_mismatched_scene_calibration_is_applied_per_call(self):
        raw = np.array([[0, 1200]], dtype=np.uint16)
        np.testing.assert_allclose(to_reflectance(raw, 0.0001, 0), [[0, 0.12]])
        np.testing.assert_allclose(to_reflectance(raw, 0.0002, -0.1), [[-0.1, 0.14]])

    def test_nonfinite_pixels_remain_nodata(self):
        actual = to_reflectance([[float("inf"), float("-inf"), np.nan]], 1, 0)
        self.assertTrue(np.all(np.isnan(actual)))

    def test_invalid_calibration_parameters_fail(self):
        for scale, offset in [(0, 1), (-1, 0), (np.inf, 0), (0.1, np.nan), ([1], 0), (True, 0)]:
            with self.subTest(scale=scale, offset=offset), self.assertRaises(ValueError):
                to_reflectance([[1]], scale, offset)
        with self.assertRaisesRegex(ValueError, "2D"):
            to_reflectance([1], 1, 0)
        with self.assertRaisesRegex(ValueError, "float32 range"):
            to_reflectance([[2]], 1e308, 0)

    def test_normalizes_each_channel_with_its_supplied_statistics(self):
        bands = np.array([[[0.1, np.nan]], [[0.5, 0.7]]])
        normalized = normalize_bands(bands, [0.05, 0.3], [0.025, 0.2])
        self.assertEqual(normalized.dtype, np.float32)
        self.assertEqual(normalized.shape, bands.shape)
        np.testing.assert_allclose(normalized, [[[2, np.nan]], [[1, 2]]])

    def test_normalization_accepts_masks_without_mutating_input(self):
        values = np.ma.array([[[1, 2]]], mask=[[[True, False]]], dtype=np.int16)
        normalized = normalize_bands(values, [1], [1])
        np.testing.assert_allclose(normalized, [[[np.nan, 1]]])
        np.testing.assert_array_equal(values.data, [[[1, 2]]])
        np.testing.assert_array_equal(values.mask, [[[True, False]]])

    def test_bad_normalization_parameters_fail(self):
        bands = [[[1]], [[2]]]
        for mean, std in [([0], [1]), ([0, 0], [1, 0]), ([0, 0], [1, -1]), ([0, np.nan], [1, 1])]:
            with self.subTest(mean=mean, std=std), self.assertRaises(ValueError):
                normalize_bands(bands, mean, std)
        with self.assertRaisesRegex(ValueError, "shape"):
            normalize_bands([[1]], [0], [1])


if __name__ == "__main__":
    unittest.main()
