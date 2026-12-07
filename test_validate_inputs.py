import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from datetime import timezone
from pathlib import Path

from validate_inputs import InputError, load_inputs


class InputValidationTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.base = Path(directory.name)
        self.config = self.base / "run.json"
        self.aoi = self.base / "aoi.geojson"
        self.weights = self.base / "weights.pt"
        weights = b"fixture bytes for checkpoint checksum validation"
        self.weights.write_bytes(weights)
        self.exterior = [[73, 20], [74, 20], [74, 21], [73, 21], [73, 20]]
        self.write_polygon(self.exterior)
        self.document = {
            "aoi": self.aoi.name,
            "acquisitions": [
                {"provider": "fixture-catalog", "collection": "sentinel-2-l2a",
                 "scene_id": "first-item", "acquired_at": "2024-01-03T10:00:00+05:30"},
                {"provider": "fixture-catalog", "collection": "sentinel-2-l2a",
                 "scene_id": "second-item", "acquired_at": "2024-01-03T04:40:00.123Z"},
            ],
            "checkpoint": {
                "path": self.weights.name, "architecture": "U-Net",
                "model_id": "test-model", "source": "local fixture",
                "sha256": hashlib.sha256(weights).hexdigest(),
            },
        }

    def write_polygon(self, *rings, feature=False):
        polygon = {"type": "Polygon", "coordinates": rings}
        document = {"type": "Feature", "geometry": polygon, "properties": {}} if feature else polygon
        self.aoi.write_text(json.dumps(document), encoding="utf-8")

    def write_config(self):
        self.config.write_text(json.dumps(self.document), encoding="utf-8")

    def reject(self, pattern):
        self.write_config()
        with self.assertRaisesRegex(InputError, pattern):
            load_inputs(self.config)

    def test_valid_polygon_feature_with_hole_and_utc_normalization(self):
        hole = [[73.2, 20.2], [73.2, 20.8], [73.8, 20.8], [73.8, 20.2], [73.2, 20.2]]
        self.write_polygon(self.exterior, hole, feature=True)
        self.write_config()
        inputs = load_inputs(self.config)
        self.assertEqual(len(inputs.aoi["coordinates"]), 2)
        earlier, later = inputs.acquisitions
        self.assertEqual(earlier.acquired_at.isoformat(), "2024-01-03T04:30:00+00:00")
        self.assertIs(later.acquired_at.tzinfo, timezone.utc)
        self.assertEqual(earlier.identity, ("fixture-catalog", "sentinel-2-l2a", "first-item"))
        self.assertEqual(inputs.checkpoint.path, self.weights)

    def test_invalid_geometry(self):
        bad_rings = [
            (self.exterior[:-1], "closed"),
            ([[73, 20], [74, 21], [74, 20], [73, 21], [73, 20]], "self-intersects"),
            ([[73, 20], [74, 20], [73.5, 20], [73.5, 21], [73, 20]], "overlapping"),
            ([[181, 20], *self.exterior[1:]], "outside longitude/latitude"),
            ([[True, 20], *self.exterior[1:]], "numeric"),
            ([[0.1, 0.1], [0.2, 0.3], [0.3, 0.5], [0.1, 0.1]], "overlapping|zero area"),
        ]
        for ring, pattern in bad_rings:
            with self.subTest(pattern=pattern):
                self.write_polygon(ring)
                self.reject(pattern)

    def test_hole_outside_exterior(self):
        outside = [[75, 20], [76, 20], [76, 21], [75, 21], [75, 20]]
        self.write_polygon(self.exterior, outside)
        self.reject("holes must lie inside")

    def test_pair_must_be_strictly_ordered_in_utc(self):
        scenes = self.document["acquisitions"]
        for timestamp in ("2024-01-03T04:29:59Z", "2024-01-03T04:30:00Z"):
            with self.subTest(timestamp=timestamp):
                scenes[1]["acquired_at"] = timestamp
                self.reject("strictly before")

    def test_timestamps_require_valid_dates_and_offsets(self):
        entry = self.document["acquisitions"][1]
        for timestamp in ("2024-01-03T04:40:00", "2024-01-03T04:40:00+01:99", "2024-02-30T04:40:00Z"):
            with self.subTest(timestamp=timestamp):
                entry["acquired_at"] = timestamp
                self.reject("acquired_at")

    def test_requires_exactly_two_acquisitions(self):
        self.document["acquisitions"].pop()
        self.reject("exactly two")

    def test_rejects_duplicate_scene_identity(self):
        self.document["acquisitions"][1]["scene_id"] = "first-item"
        self.reject("distinct scenes")

    def test_requires_all_scene_identity_fields(self):
        entry = self.document["acquisitions"][0]
        for key in ("provider", "collection", "scene_id"):
            with self.subTest(key=key):
                original = entry.pop(key)
                self.reject(key)
                entry[key] = original

    def test_rejects_incomplete_or_inconsistent_checkpoint_metadata(self):
        checkpoint = self.document["checkpoint"]
        for key in ("path", "architecture", "model_id", "source", "sha256"):
            with self.subTest(key=key):
                original = checkpoint.pop(key)
                self.reject(key)
                checkpoint[key] = original
        checkpoint["architecture"] = "resnet"
        self.reject("must be U-Net")

    def test_rejects_missing_empty_or_changed_checkpoint(self):
        self.weights.unlink()
        self.reject("non-empty file")
        self.weights.touch()
        self.reject("non-empty file")
        self.weights.write_bytes(b"changed")
        self.reject("SHA-256 mismatch")

    def test_duplicate_json_keys_are_rejected(self):
        self.config.write_text('{"aoi": "one.geojson", "aoi": "two.geojson"}', encoding="utf-8")
        with self.assertRaisesRegex(InputError, "Duplicate JSON key"):
            load_inputs(self.config)

    def test_cli_success_and_failure_from_another_directory(self):
        script = Path(__file__).with_name("validate_inputs.py")
        command = [sys.executable, str(script), str(self.config)]
        self.write_config()
        result = subprocess.run(command, cwd=self.base, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("TR-01 input validation passed", result.stdout)
        self.assertIn("fixture-catalog / sentinel-2-l2a / first-item", result.stdout)
        self.weights.write_bytes(b"changed")
        result = subprocess.run(command, cwd=self.base, capture_output=True, text=True)
        self.assertEqual(result.returncode, 2)
        self.assertIn("SHA-256 mismatch", result.stderr)
        self.assertEqual(result.stdout, "")


if __name__ == "__main__":
    unittest.main()
