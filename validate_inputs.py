"""Validate the inputs to a two-acquisition forest comparison."""

import argparse
import hashlib
import json
import re
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from fractions import Fraction
from itertools import combinations
from pathlib import Path


class InputError(ValueError):
    """An input is missing, malformed, or inconsistent."""


@dataclass(frozen=True)
class Acquisition:
    provider: str
    collection: str
    scene_id: str
    acquired_at: datetime

    @property
    def identity(self):
        return self.provider, self.collection, self.scene_id


@dataclass(frozen=True)
class Checkpoint:
    path: Path
    model_id: str
    architecture: str
    source: str
    sha256: str


@dataclass(frozen=True)
class ComparisonInputs:
    aoi: dict
    acquisitions: tuple[Acquisition, Acquisition]
    checkpoint: Checkpoint


def unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise InputError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def read_object(path):
    try:
        document = json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=unique_keys)
    except (OSError, ValueError) as error:
        raise InputError(f"Cannot read {path}: {error}") from error
    if not isinstance(document, dict):
        raise InputError(f"{path} must contain a JSON object")
    return document


def required_text(document, key, context):
    value = document.get(key)
    if not isinstance(value, str) or not value.strip():
        raise InputError(f"{context}.{key} must be a non-empty string")
    return value.strip()


def orientation(a, b, c):
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def on_segment(a, b, point):
    return all(min(start, end) <= value <= max(start, end)
               for start, end, value in zip(a, b, point))


def segments_intersect(a, b, c, d):
    abc, abd = orientation(a, b, c), orientation(a, b, d)
    cda, cdb = orientation(c, d, a), orientation(c, d, b)
    return (
        (abc * abd < 0 and cda * cdb < 0)
        or (abc == 0 and on_segment(a, b, c))
        or (abd == 0 and on_segment(a, b, d))
        or (cda == 0 and on_segment(c, d, a))
        or (cdb == 0 and on_segment(c, d, b))
    )


def ring_edges(ring):
    return list(zip(ring, ring[1:]))


def point_inside(point, ring):
    x, y = point
    crossings = 0
    for (ax, ay), (bx, by) in ring_edges(ring):
        if (ay > y) != (by > y) and x < ax + (bx - ax) * (y - ay) / (by - ay):
            crossings += 1
    return crossings % 2 == 1


def validate_ring(ring, ring_index):
    label = f"AOI ring {ring_index}"
    if not isinstance(ring, list) or len(ring) < 4:
        raise InputError(f"{label} needs at least four positions")
    points = []
    for position in ring:
        if (not isinstance(position, list) or len(position) != 2
                or any(type(value) not in (int, float) for value in position)):
            raise InputError(f"{label} requires numeric [longitude, latitude] positions")
        lon, lat = position
        if not (-180 <= lon <= 180 and -90 <= lat <= 90):
            raise InputError(f"{label} contains a position outside longitude/latitude bounds")
        # Preserve decimal collinearity in the topology checks.
        points.append((Fraction(str(lon)), Fraction(str(lat))))

    if points[0] != points[-1]:
        raise InputError(f"{label} must be closed by repeating its first position")
    if len(set(points[:-1])) != len(points) - 1:
        raise InputError(f"{label} contains a repeated vertex")
    if max(point[0] for point in points) - min(point[0] for point in points) >= 180:
        raise InputError(f"{label} must fit in a compact longitude span without crossing the antimeridian")

    edges = ring_edges(points)
    for index, (a, b) in enumerate(edges):
        c = edges[(index + 1) % len(edges)][1]
        if orientation(a, b, c) == 0 and (on_segment(a, b, c) or on_segment(b, c, a)):
            raise InputError(f"{label} contains overlapping adjacent edges")
        for other_index in range(index + 2, len(edges)):
            if index == 0 and other_index == len(edges) - 1:
                continue
            if segments_intersect(a, b, *edges[other_index]):
                raise InputError(f"{label} self-intersects")
    if sum(orientation(points[0], a, b) for a, b in edges) == 0:
        raise InputError(f"{label} has zero area")
    return points


def load_aoi(path):
    document = read_object(path)
    geometry = document.get("geometry") if document.get("type") == "Feature" else document
    if not isinstance(geometry, dict) or geometry.get("type") != "Polygon":
        raise InputError("AOI must be a GeoJSON Polygon or a Feature containing one")
    if "crs" in document or "crs" in geometry:
        raise InputError("AOI must use GeoJSON WGS 84 longitude/latitude without a CRS override")
    coordinates = geometry.get("coordinates")
    if not isinstance(coordinates, list) or not coordinates:
        raise InputError("AOI Polygon requires at least an exterior ring")

    exterior, *holes = [validate_ring(ring, index) for index, ring in enumerate(coordinates)]
    for first, second in combinations([exterior, *holes], 2):
        if any(segments_intersect(*edge, *other)
               for edge in ring_edges(first) for other in ring_edges(second)):
            raise InputError("AOI rings must have disjoint boundaries")
    if any(not point_inside(hole[0], exterior) for hole in holes):
        raise InputError("AOI holes must lie inside the exterior ring")
    for first, second in combinations(holes, 2):
        if point_inside(first[0], second) or point_inside(second[0], first):
            raise InputError("AOI holes must not be nested")
    return {"type": "Polygon", "coordinates": coordinates}


def load_acquisitions(entries):
    if not isinstance(entries, list) or len(entries) != 2:
        raise InputError("acquisitions must contain exactly two entries, earlier then later")

    acquisitions = []
    for index, entry in enumerate(entries):
        context = f"acquisitions[{index}]"
        if not isinstance(entry, dict):
            raise InputError(f"{context} must be an object")
        timestamp = required_text(entry, "acquired_at", context)
        if not re.fullmatch(
            r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}"
            r"(?:\.[0-9]{1,6})?(?:Z|[+-](?:[01][0-9]|2[0-3]):[0-5][0-9])",
            timestamp,
        ):
            raise InputError(f"{context}.acquired_at must be an ISO 8601 timestamp with a timezone")
        try:
            acquired_at = datetime.fromisoformat(timestamp).astimezone(timezone.utc)
        except (ValueError, OverflowError) as error:
            raise InputError(f"{context}.acquired_at is not a valid acquisition timestamp") from error
        acquisitions.append(Acquisition(
            provider=required_text(entry, "provider", context),
            collection=required_text(entry, "collection", context),
            scene_id=required_text(entry, "scene_id", context),
            acquired_at=acquired_at,
        ))

    earlier, later = acquisitions
    if earlier.identity == later.identity:
        raise InputError("Acquisitions must identify two distinct scenes")
    if earlier.acquired_at >= later.acquired_at:
        raise InputError("The earlier acquisition must be strictly before the later one")
    return earlier, later


def load_checkpoint(document, base_dir):
    if not isinstance(document, dict):
        raise InputError("checkpoint must be an object")
    architecture = required_text(document, "architecture", "checkpoint")
    if architecture.casefold() != "u-net":
        raise InputError("checkpoint.architecture must be U-Net")
    model_id = required_text(document, "model_id", "checkpoint")
    source = required_text(document, "source", "checkpoint")
    checksum = required_text(document, "sha256", "checkpoint").lower()
    if not re.fullmatch(r"[0-9a-f]{64}", checksum):
        raise InputError("checkpoint.sha256 must contain 64 hexadecimal characters")
    path = base_dir / required_text(document, "path", "checkpoint")
    try:
        if not path.is_file() or path.stat().st_size == 0:
            raise InputError(f"Checkpoint must be a non-empty file: {path}")
        with path.open("rb") as checkpoint_file:
            actual = hashlib.file_digest(checkpoint_file, "sha256").hexdigest()
    except OSError as error:
        raise InputError(f"Cannot read checkpoint {path}: {error}") from error
    if actual != checksum:
        raise InputError(f"Checkpoint SHA-256 mismatch: {path}")
    return Checkpoint(path, model_id, architecture, source, checksum)


def load_inputs(config_path):
    """Load validated inputs from a JSON configuration."""
    config_path = Path(config_path).absolute()
    return validate_inputs(read_object(config_path), config_path.parent)


def validate_inputs(config, base_dir):
    aoi = load_aoi(base_dir / required_text(config, "aoi", "config"))
    acquisitions = load_acquisitions(config.get("acquisitions"))
    checkpoint = load_checkpoint(config.get("checkpoint"), base_dir)
    return ComparisonInputs(aoi, acquisitions, checkpoint)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path, help="Path to the TR-01 JSON configuration")
    args = parser.parse_args()
    try:
        inputs = load_inputs(args.config)
    except InputError as error:
        print(f"Invalid comparison inputs: {error}", file=sys.stderr)
        return 2

    print("TR-01 input validation passed.")
    for acquisition in inputs.acquisitions:
        print(f"{' / '.join(acquisition.identity)} at {acquisition.acquired_at.isoformat()}")
    print(f"U-Net checkpoint SHA-256 verified for {inputs.checkpoint.model_id}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
