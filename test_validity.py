"""Offline regression tests for TR-05."""

import unittest

import numpy as np

from validity import compare_validity, valid_pixels


class ValidityTests(unittest.TestCase):
    def test_excludes_unusable_scene_classes_even_if_requested(self):
        aoi = np.ones((1, 12), dtype=bool)
        reflectance = np.ones((4, 1, 12))
        scl = np.arange(12).reshape(1, 12)
        expected = [[False, False, True, False, True, True, True, True, False, False, False, True]]
        np.testing.assert_array_equal(valid_pixels(aoi, reflectance, scl, range(12)), expected)

    def test_combines_aoi_allowed_classes_and_validity_of_every_band(self):
        aoi = np.array([[True, False, True], [True, True, True]])
        reflectance = np.ma.array(np.ones((4, 2, 3)), mask=False)
        reflectance[0, 0, 2] = np.inf
        reflectance[3, 1, 1] = np.ma.masked
        scl = np.ma.array([[4., 4., 4.], [5., 4., np.nan]], mask=False)
        expected = [[True, False, False], [False, False, False]]
        np.testing.assert_array_equal(valid_pixels(aoi, reflectance, scl, [4]), expected)

    def test_buffer_uses_square_distance_without_wrapping(self):
        aoi = np.ones((3, 4), dtype=bool)
        aoi[0, 0] = False
        reflectance = np.ones((4, 3, 4))
        scl = np.full((3, 4), 4)
        scl[0, 0] = 9
        expected = [[False, False, True, True], [False, False, True, True], [True] * 4]
        np.testing.assert_array_equal(valid_pixels(aoi, reflectance, scl, [4], 1), expected)
        np.testing.assert_array_equal(valid_pixels(aoi, reflectance, scl, [4], 40),
                                      np.zeros(aoi.shape, dtype=bool))

    def test_masked_scl_is_unknown_but_does_not_seed_cloud_buffer(self):
        aoi = np.ones((1, 2), dtype=bool)
        reflectance = np.ones((4, 1, 2))
        scl = np.ma.array([[4, 9]], mask=[[False, True]])
        np.testing.assert_array_equal(valid_pixels(aoi, reflectance, scl, [4], 1), [[True, False]])

    def test_compare_partitions_aoi_and_reports_coverage(self):
        aoi = np.array([[True, True], [True, False]])
        earlier = np.array([[True, False], [True, True]])
        later = np.array([[True, True], [False, True]])
        result = compare_validity(aoi, earlier, later)
        np.testing.assert_array_equal(result.comparable, [[True, False], [False, False]])
        np.testing.assert_array_equal(result.unknown, [[False, True], [True, False]])
        self.assertEqual(result.aoi_count, 3)
        self.assertEqual(result.comparable_count, 1)
        self.assertAlmostEqual(result.coverage_fraction, 1 / 3)

    def test_zero_coverage_and_empty_aoi(self):
        yes = np.array([[True]])
        no = np.array([[False]])
        result = compare_validity(yes, yes, no)
        self.assertEqual(result.coverage_fraction, 0)
        self.assertTrue(result.unknown[0, 0])
        self.assertIsNone(compare_validity(no, yes, yes).coverage_fraction)

    def test_shape_and_invalid_settings_errors(self):
        aoi = np.ones((1, 2), dtype=bool)
        reflectance = np.ones((4, 1, 2))
        scl = np.full((1, 2), 4)
        with self.assertRaisesRegex(ValueError, "reflectance"):
            valid_pixels(aoi, reflectance[:, :, :1], scl, [4])
        with self.assertRaisesRegex(ValueError, "scl"):
            valid_pixels(aoi, reflectance, scl[:, :1], [4])
        with self.assertRaisesRegex(ValueError, "SCL codes|scl_valid_classes"):
            valid_pixels(aoi, reflectance, scl, [12])
        with self.assertRaisesRegex(ValueError, "cloud_buffer_pixels"):
            valid_pixels(aoi, reflectance, scl, [4], -1)
        with self.assertRaisesRegex(ValueError, "same shape"):
            compare_validity(aoi, aoi, aoi[:, :1])


if __name__ == "__main__":
    unittest.main()
