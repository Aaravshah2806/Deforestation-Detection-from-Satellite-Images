import json
import subprocess
import sys
import unittest
from pathlib import Path

import test_validate_inputs
from run_manifest import SOFTWARE_VERSION, build_manifest, write_manifest
from validate_inputs import InputError


class ManifestTests(unittest.TestCase):
    def setUp(self):
        self.fixture = test_validate_inputs.InputValidationTests()
        self.addCleanup(self.fixture.doCleanups)
        self.fixture.setUp()
        self.config = self.fixture.config
        self.document = self.fixture.document
        self.output = self.fixture.base / "manifest.json"
        self.assets = {"B02": "blue", "B03": "green", "B04": "red", "B08": "nir", "SCL": "scl"}
        for scene in self.document["acquisitions"]:
            scene.update(
                assets=dict(self.assets),
                reflectance_scale=[0.0001] * 4,
                reflectance_offset=[0, 0, 0, 0],
            )
        self.document["acquisitions"][1]["reflectance_offset"] = [-0.1, -0.2, -0.3, -0.4]
        self.document.update(
            band_order=["B02", "B03", "B04", "B08"],
            preprocessing={
                "input_units": "surface_reflectance",
                "normalization": {"mean": [0.1, 0.2, 0.3, 0.4], "std": [0.2, 0.2, 0.3, 0.3]},
                "reflectance_resampling": "bilinear",
                "scl_resampling": "nearest",
                "scl_valid_classes": [4, 5, 6],
                "cloud_buffer_pixels": 1,
                "aoi_pixel_inclusion": "pixel_center",
            },
            target_grid={
                "crs": "EPSG:6933",
                "transform": [10, 0, 7000000, 0, -10, 2600000],
                "width": 30,
                "height": 20,
            },
            forest_threshold=0.55,
        )

    def run_cli(self):
        script = Path(__file__).with_name("run_manifest.py").resolve()
        return subprocess.run(
            [sys.executable, "-B", str(script), str(self.config), "--output", str(self.output)],
            cwd=self.fixture.base,
            capture_output=True,
            text=True,
        )

    def test_cli_validates_tr01_and_persists_all_tr02_fields(self):
        self.fixture.write_config()
        result = self.run_cli()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("TR-01 input validation passed", result.stdout)
        self.assertIn("TR-02 manifest saved", result.stdout)
        manifest = json.loads(self.output.read_text(encoding="utf-8"))
        self.assertEqual(manifest["schema_version"], 1)
        self.assertEqual(manifest["software_version"], SOFTWARE_VERSION)
        self.assertRegex(manifest["run_id"], r"^[0-9a-f]{64}$")
        self.assertEqual(manifest["aoi"], {"type": "Polygon", "coordinates": [self.fixture.exterior]})
        self.assertEqual(manifest["band_order"], self.document["band_order"])
        self.assertEqual(manifest["preprocessing"], self.document["preprocessing"])
        self.assertEqual(manifest["target_grid"], dict(self.document["target_grid"], pixel_size=[10, 10]))
        self.assertEqual(manifest["forest_threshold"], 0.55)
        self.assertEqual(manifest["model"], {
            "id": "test-model", "architecture": "U-Net", "sha256": self.document["checkpoint"]["sha256"],
        })
        expected_times = ("2024-01-03T04:30:00Z", "2024-01-03T04:40:00.123000Z")
        for scene, expected, utc in zip(
            manifest["acquisitions"], self.document["acquisitions"], expected_times,
        ):
            self.assertEqual(scene, dict(expected, acquired_at=utc))

    def test_secrets_and_local_paths_are_excluded(self):
        url = "https://example.invalid/asset?sig=temporary-secret"
        self.document["authorization"] = "Bearer test-bearer"
        self.document["acquisitions"][0]["href"] = url
        self.document["acquisitions"][0]["assets"]["download_url"] = url
        self.document["checkpoint"]["source"] = url
        self.document["checkpoint"]["api_key"] = "test-api-key"
        self.document["preprocessing"]["access_token"] = "test-access-token"
        self.fixture.write_config()
        result = self.run_cli()
        self.assertEqual(result.returncode, 0, result.stderr)
        contents = self.output.read_text(encoding="utf-8")
        for secret in (url, "test-bearer", "test-api-key", "test-access-token", "weights.pt", "aoi.geojson"):
            with self.subTest(secret=secret):
                self.assertNotIn(secret, contents)

    def test_manifest_rejects_urls_in_identifier_fields(self):
        url = "https://example.invalid/asset?sig=temporary-secret"
        earlier = self.document["acquisitions"][0]
        for fields, key in (
            (earlier, "provider"), (earlier, "collection"), (earlier, "scene_id"),
            (earlier["assets"], "B02"), (self.document["checkpoint"], "model_id"),
        ):
            with self.subTest(key=key):
                original = fields[key]
                fields[key] = url
                self.fixture.write_config()
                with self.assertRaisesRegex(InputError, "stable catalog or model identifier") as error:
                    build_manifest(self.config)
                self.assertNotIn(url, str(error.exception))
                fields[key] = original

    def test_rejects_missing_metadata_and_bad_processing_parameters(self):
        earlier = self.document["acquisitions"][0]
        settings = self.document["preprocessing"]
        grid = self.document["target_grid"]
        cases = [
            (earlier["assets"], "SCL", None, "assets.SCL"),
            (earlier, "reflectance_scale", [0.0001], "reflectance_scale"),
            (earlier, "reflectance_offset", [0, 0, 0, float("inf")], "finite number"),
            (self.document, "band_order", ["B02"] * 4, "band_order"),
            (self.document, "band_order", [{"bad": "band"}] * 4, "band_order"),
            (self.document, "forest_threshold", 1.1, "between 0 and 1"),
            (self.document, "forest_threshold", True, "finite number"),
            (self.document, "forest_threshold", float("nan"), "finite number"),
            (settings, "scl_resampling", "bilinear", "scl_resampling"),
            (settings, "scl_valid_classes", [4, 4], "distinct integers"),
            (settings, "scl_valid_classes", [4, 9], "unusable class"),
            (settings, "cloud_buffer_pixels", -1, "cloud_buffer_pixels"),
            (settings["normalization"], "std", [0, 1, 1, 1], "positive"),
            (grid, "crs", "", "target_grid.crs"),
            (grid, "width", 0, "target_grid.width"),
            (grid, "height", True, "target_grid.height"),
            (grid, "transform", [10, 0, 0, 0, 10, 0], "north-up"),
        ]
        for fields, key, invalid, pattern in cases:
            with self.subTest(key=key, invalid=invalid):
                original = fields[key]
                fields[key] = invalid
                self.fixture.write_config()
                with self.assertRaisesRegex(InputError, pattern):
                    build_manifest(self.config)
                fields[key] = original

    def test_invalid_tr02_input_writes_no_manifest(self):
        del self.document["target_grid"]
        self.fixture.write_config()
        result = self.run_cli()
        self.assertEqual(result.returncode, 2)
        self.assertIn("config.target_grid", result.stderr)
        self.assertEqual(result.stdout, "")
        self.assertFalse(self.output.exists())

    def test_reversed_dates_and_tampered_checkpoint_write_no_manifest(self):
        self.document["acquisitions"].reverse()
        self.fixture.write_config()
        result = self.run_cli()
        self.assertEqual(result.returncode, 2)
        self.assertIn("strictly before", result.stderr)
        self.assertFalse(self.output.exists())
        self.document["acquisitions"].reverse()
        self.fixture.write_config()
        self.fixture.weights.write_bytes(b"tampered")
        result = self.run_cli()
        self.assertEqual(result.returncode, 2)
        self.assertIn("SHA-256 mismatch", result.stderr)
        self.assertFalse(self.output.exists())

    def test_identical_retry_succeeds_and_different_run_preserves_original(self):
        self.fixture.write_config()
        first = build_manifest(self.config)
        write_manifest(first, self.output)
        original = self.output.read_bytes()
        result = self.run_cli()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.document["band_order"].reverse()
        self.fixture.write_config()
        second = build_manifest(self.config)
        self.assertEqual(second["band_order"], self.document["band_order"])
        self.assertNotEqual(first["run_id"], second["run_id"])
        result = self.run_cli()
        self.assertEqual(result.returncode, 2)
        self.assertIn("already exists with different contents", result.stderr)
        self.assertEqual(self.output.read_bytes(), original)
        self.assertEqual(list(self.output.parent.glob(".manifest-*")), [])


if __name__ == "__main__":
    unittest.main()