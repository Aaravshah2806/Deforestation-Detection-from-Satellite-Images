"""Validate TR-01 inputs and write their TR-02 run manifest."""

import argparse
import hashlib
import json
import os
import re
import sys
import tempfile
from pathlib import Path

from validate_inputs import InputError, read_object, required_text, validate_inputs


SOFTWARE_VERSION = "0.2.0"
SPECTRAL_BANDS = ("B02", "B03", "B04", "B08")
ASSET_ROLES = (*SPECTRAL_BANDS, "SCL")
# Sentinel-2 L2A codes for missing/defective data and atmospheric obstruction.
UNUSABLE_SCL_CLASSES = frozenset({0, 1, 3, 8, 9, 10})


def required_object(document, key, context):
    value = document.get(key)
    if not isinstance(value, dict):
        raise InputError(f"{context}.{key} must be an object")
    return value


def stable_id(value, context):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", value):
        raise InputError(f"{context} must be a stable catalog or model identifier, without URLs or paths")
    return value


def number(value, context):
    if type(value) not in (int, float) or not -sys.float_info.max <= value <= sys.float_info.max:
        raise InputError(f"{context} must be a finite number")
    return float(value)


def number_list(document, key, context, count):
    label = f"{context}.{key}"
    values = document.get(key)
    if not isinstance(values, list) or len(values) != count:
        raise InputError(f"{label} must contain {count} numbers")
    return [number(value, f"{label}[{index}]") for index, value in enumerate(values)]


def integer(document, key, context, minimum):
    value = document.get(key)
    if type(value) is not int or value < minimum:
        raise InputError(f"{context}.{key} must be an integer >= {minimum}")
    return value


def choice(document, key, context, options):
    value = required_text(document, key, context)
    if value not in options:
        raise InputError(f"{context}.{key} must be one of: {', '.join(options)}")
    return value


def scene_provenance(entry, acquisition, index, band_count):
    context = f"acquisitions[{index}]"
    assets = required_object(entry, "assets", context)
    asset_ids = {
        role: stable_id(required_text(assets, role, f"{context}.assets"), f"{context}.assets.{role}")
        for role in ASSET_ROLES
    }
    return {
        "provider": stable_id(acquisition.provider, f"{context}.provider"),
        "collection": stable_id(acquisition.collection, f"{context}.collection"),
        "scene_id": stable_id(acquisition.scene_id, f"{context}.scene_id"),
        "acquired_at": acquisition.acquired_at.isoformat().replace("+00:00", "Z"),
        "assets": asset_ids,
        "reflectance_scale": number_list(entry, "reflectance_scale", context, band_count),
        "reflectance_offset": number_list(entry, "reflectance_offset", context, band_count),
    }


def preprocessing_settings(config, band_count):
    context = "preprocessing"
    settings = required_object(config, context, "config")
    normalization = required_object(settings, "normalization", context)
    mean = number_list(normalization, "mean", "preprocessing.normalization", band_count)
    std = number_list(normalization, "std", "preprocessing.normalization", band_count)
    if any(value <= 0 for value in std):
        raise InputError("preprocessing.normalization.std entries must be positive")

    scl_classes = settings.get("scl_valid_classes")
    if (not isinstance(scl_classes, list) or not scl_classes
            or any(type(value) is not int or not 0 <= value <= 11 for value in scl_classes)
            or len(set(scl_classes)) != len(scl_classes)):
        raise InputError("preprocessing.scl_valid_classes must contain distinct integers from 0 to 11")
    if UNUSABLE_SCL_CLASSES.intersection(scl_classes):
        raise InputError("preprocessing.scl_valid_classes includes an unusable class")
    return {
        "input_units": choice(settings, "input_units", context, ("surface_reflectance",)),
        "normalization": {"mean": mean, "std": std},
        "reflectance_resampling": choice(
            settings, "reflectance_resampling", context, ("nearest", "bilinear", "cubic", "average")
        ),
        "scl_resampling": choice(settings, "scl_resampling", context, ("nearest",)),
        "scl_valid_classes": sorted(scl_classes),
        "cloud_buffer_pixels": integer(settings, "cloud_buffer_pixels", context, 0),
        "aoi_pixel_inclusion": choice(settings, "aoi_pixel_inclusion", context, ("pixel_center",)),
    }


def target_grid(config):
    context = "target_grid"
    grid = required_object(config, context, "config")
    crs = required_text(grid, "crs", context)
    if not re.fullmatch(r"EPSG:[1-9][0-9]*", crs):
        raise InputError("target_grid.crs must be an EPSG identifier such as EPSG:6933")
    transform = number_list(grid, "transform", context, 6)
    x_scale, x_skew, _, y_skew, y_scale, _ = transform
    if x_scale <= 0 or y_scale >= 0 or x_skew != 0 or y_skew != 0:
        raise InputError("target_grid.transform must describe a north-up grid with positive pixel sizes")
    return {
        "crs": crs,
        "transform": transform,
        "width": integer(grid, "width", context, 1),
        "height": integer(grid, "height", context, 1),
        "pixel_size": [x_scale, -y_scale],
    }


def build_manifest(config_path, *, config=None):
    """Build a deterministic manifest from an input configuration and local files."""
    path = Path(config_path).absolute()
    if config is None:
        config = read_object(path)
    inputs = validate_inputs(config, path.parent)

    bands = config.get("band_order")
    if (not isinstance(bands, list) or len(bands) != len(SPECTRAL_BANDS)
            or any(not isinstance(band, str) for band in bands)
            or set(bands) != set(SPECTRAL_BANDS)):
        raise InputError("band_order must list B02, B03, B04, and B08 exactly once in model channel order")

    threshold = number(config.get("forest_threshold"), "forest_threshold")
    if not 0 <= threshold <= 1:
        raise InputError("forest_threshold must be between 0 and 1")

    model_id = stable_id(inputs.checkpoint.model_id, "checkpoint.model_id")
    payload = {
        "schema_version": 1,
        "software_version": SOFTWARE_VERSION,
        "aoi": inputs.aoi,
        "acquisitions": [
            scene_provenance(entry, scene, index, len(bands))
            for index, (entry, scene) in enumerate(zip(config["acquisitions"], inputs.acquisitions))
        ],
        "band_order": bands,
        "preprocessing": preprocessing_settings(config, len(bands)),
        "target_grid": target_grid(config),
        "model": {"id": model_id, "architecture": "U-Net", "sha256": inputs.checkpoint.sha256},
        "forest_threshold": threshold,
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return {"run_id": hashlib.sha256(canonical.encode("utf-8")).hexdigest(), **payload}


def write_manifest(manifest, path):
    """Publish the full file atomically without replacing an existing output."""
    path = Path(path)
    encoded = (json.dumps(manifest, indent=2, allow_nan=False) + "\n").encode("utf-8")
    with tempfile.TemporaryDirectory(prefix=".manifest-", dir=path.parent) as directory:
        staged = Path(directory) / "manifest.json"
        staged.write_bytes(encoded)
        try:
            if os.name == "nt":
                # Windows rename fails atomically if the destination exists.
                os.rename(staged, path)
            else:
                os.link(staged, path)
        except FileExistsError:
            if path.is_symlink() or not path.is_file() or path.read_bytes() != encoded:
                raise InputError(f"Manifest output already exists with different contents: {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path, help="Path to a JSON run configuration")
    parser.add_argument("--output", type=Path, required=True, help="Path for the manifest JSON")
    args = parser.parse_args()
    try:
        manifest = build_manifest(args.config)
        write_manifest(manifest, args.output)
    except (InputError, OSError) as error:
        print(f"Cannot create run manifest: {error}", file=sys.stderr)
        return 2
    print("TR-01 input validation passed.")
    print(f"TR-02 manifest saved to {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
