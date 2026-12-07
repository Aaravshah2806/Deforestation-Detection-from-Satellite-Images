import hashlib
import json
from pathlib import Path

demo = Path("demo_inputs")
demo.mkdir(exist_ok=False)

aoi = {
    "type": "Polygon",
    "coordinates": [[[73.80, 20.00], [73.85, 20.00], [73.85, 20.05],
                     [73.80, 20.05], [73.80, 20.00]]],
}
(demo / "pilot-aoi.geojson").write_text(json.dumps(aoi), encoding="utf-8")

fixture = b"Temporary file for testing TR-01 and TR-02"
(demo / "fixture.pt").write_bytes(fixture)

bands = ["B02", "B03", "B04", "B08"]
config = {
    "aoi": "pilot-aoi.geojson",
    "acquisitions": [
        {
            "provider": "demo-catalog",
            "collection": "sentinel-2-l2a",
            "scene_id": scene_id,
            "acquired_at": timestamp,
            "assets": {"B02": "blue", "B03": "green", "B04": "red",
                       "B08": "nir", "SCL": "scl"},
            "reflectance_scale": [0.0001] * 4,
            "reflectance_offset": [0] * 4,
        }
        for scene_id, timestamp in [
            ("demo-before", "2024-01-03T04:30:00Z"),
            ("demo-after", "2024-02-02T04:30:00Z"),
        ]
    ],
    "checkpoint": {
        "path": "fixture.pt",
        "architecture": "U-Net",
        "model_id": "demo-unet",
        "source": "Local test fixture",
        "sha256": hashlib.sha256(fixture).hexdigest(),
    },
    "band_order": bands,
    "preprocessing": {
        "input_units": "surface_reflectance",
        "normalization": {"mean": [0.1] * 4, "std": [0.2] * 4},
        "reflectance_resampling": "bilinear",
        "scl_resampling": "nearest",
        "scl_valid_classes": [4, 5, 6],
        "cloud_buffer_pixels": 0,
        "aoi_pixel_inclusion": "pixel_center",
    },
    "target_grid": {
        "crs": "EPSG:32643",
        "transform": [10, 0, 370000, 0, -10, 2220000],
        "width": 1000,
        "height": 1000,
    },
    "forest_threshold": 0.55,
}

(demo / "run.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
print("Created demo_inputs/run.json")