"""Deterministic, label-blind real-video partitions for the C16 route.

The builder intentionally reads exactly one top-level field from the pinned
MultiSports train/validation container: ``train_videos``.  Fine action labels,
ground-truth tubes, geometry and validation identities are outside this
module's data contract.
"""

from __future__ import annotations

from hashlib import sha256
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

from .firewall import assert_label_free_training_metadata
from .problem_audit import (
    EXPECTED_SPORTS,
    EXPECTED_TRAIN_VIDEOS,
    MULTISPORTS_TRAINVAL_BYTES,
    MULTISPORTS_TRAINVAL_SHA256,
    load_pinned_multisports_trainval,
)


REAL_VIDEO_MANIFEST_SCHEMA_VERSION = "c16.real-video-split-manifest.v1"
REAL_VIDEO_SPLIT_SALT = "C16-REAL-V1"
REAL_VIDEO_DIAGNOSTIC_FRACTION = 0.20
MULTISPORTS_REPOSITORY_ID = "MCG-NJU/SportsAction"
MULTISPORTS_REPOSITORY_REVISION = "01600ce7eabbf42a5ee7c82b82f49a11597b3a5f"
MULTISPORTS_TRAINVAL_LOGICAL_PATH = "data/trainval/multisports_GT.pkl"

EXPECTED_TRAIN_VIDEOS_BY_SPORT = {
    "aerobic_gymnastics": 391,
    "basketball": 379,
    "football": 402,
    "volleyball": 402,
}
EXPECTED_DIAGNOSTIC_VIDEOS_BY_SPORT = {
    sport: math.ceil(count * REAL_VIDEO_DIAGNOSTIC_FRACTION)
    for sport, count in EXPECTED_TRAIN_VIDEOS_BY_SPORT.items()
}
EXPECTED_DIAGNOSTIC_VIDEOS = sum(EXPECTED_DIAGNOSTIC_VIDEOS_BY_SPORT.values())
EXPECTED_CORE_VIDEOS = EXPECTED_TRAIN_VIDEOS - EXPECTED_DIAGNOSTIC_VIDEOS


class C16RealVideoManifestError(ValueError):
    """Raised when the label-blind split contract cannot be proven."""


def canonical_real_video_sha256(payload: Mapping[str, Any]) -> str:
    """Hash one JSON-compatible C16 real-video payload deterministically."""

    encoded = json.dumps(
        payload, ensure_ascii=False, separators=(",", ":"), sort_keys=True
    ).encode("utf-8")
    return sha256(encoded).hexdigest()


def real_video_sort_sha256(video_id: str) -> str:
    """Return ``SHA256(UTF8(salt) || UTF8(video_id))`` from the frozen rule."""

    _validate_video_id(video_id)
    return sha256((REAL_VIDEO_SPLIT_SALT + video_id).encode("utf-8")).hexdigest()


def _validate_video_id(video_id: Any) -> tuple[str, str]:
    if not isinstance(video_id, str) or not video_id:
        raise C16RealVideoManifestError("video_id must be a non-empty string")
    if video_id.startswith("/") or "\\" in video_id or video_id.endswith(".mp4"):
        raise C16RealVideoManifestError(f"non-canonical video_id: {video_id!r}")
    parts = video_id.split("/")
    if len(parts) != 2 or any(part in {"", ".", ".."} for part in parts):
        raise C16RealVideoManifestError(f"video_id must be '<sport>/<stem>': {video_id!r}")
    sport, stem = parts
    if sport not in EXPECTED_SPORTS:
        raise C16RealVideoManifestError(f"unexpected sport in video_id: {sport!r}")
    return sport, stem


def _training_video_ids_only(
    dataset_index: Mapping[str, Any],
    *,
    expected_total: int = EXPECTED_TRAIN_VIDEOS,
) -> tuple[str, ...]:
    """Project only official training identities from a guarded dataset index.

    Do not replace the direct ``train_videos`` access with schema enumeration:
    tests use a poison mapping to prove that no label/GT/validation key is read.
    """

    try:
        partitions = dataset_index["train_videos"]
    except KeyError as exc:
        raise C16RealVideoManifestError("train_videos is missing") from exc
    if not isinstance(partitions, (list, tuple)) or len(partitions) != 1:
        raise C16RealVideoManifestError("train_videos must contain exactly one partition")
    videos = partitions[0]
    if not isinstance(videos, (list, tuple)):
        raise C16RealVideoManifestError("train_videos[0] must be a list or tuple")
    if len(videos) != expected_total or len(set(videos)) != expected_total:
        raise C16RealVideoManifestError("training video identity/count contract failed")
    for video_id in videos:
        _validate_video_id(video_id)
    return tuple(videos)


def build_real_video_split_manifest(
    dataset_index: Mapping[str, Any],
    *,
    enforce_official_counts: bool = True,
) -> Mapping[str, Any]:
    """Build the frozen label-blind train-core/train-diagnostic manifest."""

    expected_total = EXPECTED_TRAIN_VIDEOS if enforce_official_counts else sum(
        len(values)
        for values in _group_video_ids_for_test(dataset_index).values()
    )
    video_ids = _training_video_ids_only(dataset_index, expected_total=expected_total)

    grouped: dict[str, list[str]] = {sport: [] for sport in EXPECTED_SPORTS}
    for video_id in video_ids:
        sport, _ = _validate_video_id(video_id)
        grouped[sport].append(video_id)

    if enforce_official_counts:
        observed_counts = {sport: len(grouped[sport]) for sport in EXPECTED_SPORTS}
        if observed_counts != EXPECTED_TRAIN_VIDEOS_BY_SPORT:
            raise C16RealVideoManifestError(
                f"per-sport training counts changed: {observed_counts!r}"
            )

    records: list[Mapping[str, Any]] = []
    per_sport: dict[str, Mapping[str, int]] = {}
    for sport in EXPECTED_SPORTS:
        ranked = sorted(
            grouped[sport], key=lambda video_id: (real_video_sort_sha256(video_id), video_id)
        )
        diagnostic_count = math.ceil(len(ranked) * REAL_VIDEO_DIAGNOSTIC_FRACTION)
        per_sport[sport] = {
            "total": len(ranked),
            "train_diagnostic": diagnostic_count,
            "train_core": len(ranked) - diagnostic_count,
        }
        for rank, video_id in enumerate(ranked):
            records.append(
                {
                    "video_id": video_id,
                    "coarse_theme": sport,
                    "sort_sha256": real_video_sort_sha256(video_id),
                    "rank_within_sport": rank,
                    "partition": (
                        "train_diagnostic" if rank < diagnostic_count else "train_core"
                    ),
                    "media_archive": f"data/trainval/{sport}.tar",
                    "media_member": f"{video_id}.mp4",
                }
            )

    core_count = sum(record["partition"] == "train_core" for record in records)
    diagnostic_count = len(records) - core_count
    base: dict[str, Any] = {
        "schema_version": REAL_VIDEO_MANIFEST_SCHEMA_VERSION,
        "status": "FROZEN_LABEL_BLIND_PARTITION",
        "source": {
            "repository_id": MULTISPORTS_REPOSITORY_ID,
            "revision": MULTISPORTS_REPOSITORY_REVISION,
            "logical_path": MULTISPORTS_TRAINVAL_LOGICAL_PATH,
            "bytes": MULTISPORTS_TRAINVAL_BYTES,
            "sha256": MULTISPORTS_TRAINVAL_SHA256,
        },
        "rule": {
            "salt_utf8": REAL_VIDEO_SPLIT_SALT,
            "sort_key": "sha256(utf8(salt) || utf8(video_id))",
            "within": "coarse_theme",
            "diagnostic_fraction": REAL_VIDEO_DIAGNOSTIC_FRACTION,
            "rounding": "ceil",
            "tie_breaker": "video_id_utf8_lexicographic",
        },
        "counts": {
            "total": len(records),
            "train_core": core_count,
            "train_diagnostic": diagnostic_count,
            "per_sport": per_sport,
        },
        "policy": {
            "top_level_dataset_fields_read": ["train_videos"],
            "fine_action_labels_read": False,
            "ground_truth_tubes_read": False,
            "validation_identities_read": False,
            "heldout_test_artifact_accessed": False,
            "eligible_for_model_input": False,
            "train_core_projection_required_for_model_input": True,
        },
        "records": records,
    }
    base["manifest_sha256"] = canonical_real_video_sha256(base)
    verify_real_video_split_manifest(base, enforce_official_counts=enforce_official_counts)
    return base


def _group_video_ids_for_test(dataset_index: Mapping[str, Any]) -> Mapping[str, Sequence[str]]:
    """Return counts without touching any field except ``train_videos``.

    This helper exists only to support small deterministic unit-test fixtures;
    production callers must leave ``enforce_official_counts=True``.
    """

    try:
        partitions = dataset_index["train_videos"]
    except KeyError as exc:
        raise C16RealVideoManifestError("train_videos is missing") from exc
    if not isinstance(partitions, (list, tuple)) or len(partitions) != 1:
        raise C16RealVideoManifestError("train_videos must contain exactly one partition")
    videos = partitions[0]
    if not isinstance(videos, (list, tuple)):
        raise C16RealVideoManifestError("train_videos[0] must be a list or tuple")
    grouped: dict[str, list[str]] = {sport: [] for sport in EXPECTED_SPORTS}
    for video_id in videos:
        sport, _ = _validate_video_id(video_id)
        grouped[sport].append(video_id)
    return grouped


def verify_real_video_split_manifest(
    manifest: Mapping[str, Any],
    *,
    enforce_official_counts: bool = True,
) -> None:
    """Fail closed if a serialized split manifest has drifted or leaked labels."""

    if manifest.get("schema_version") != REAL_VIDEO_MANIFEST_SCHEMA_VERSION:
        raise C16RealVideoManifestError("unexpected real-video manifest schema")
    stored_digest = manifest.get("manifest_sha256")
    unsigned = dict(manifest)
    unsigned.pop("manifest_sha256", None)
    if stored_digest != canonical_real_video_sha256(unsigned):
        raise C16RealVideoManifestError("real-video manifest SHA-256 mismatch")
    records = manifest.get("records")
    if not isinstance(records, list):
        raise C16RealVideoManifestError("records must be a list")
    identities: set[str] = set()
    observed_by_sport = {sport: 0 for sport in EXPECTED_SPORTS}
    records_by_sport: dict[str, list[Mapping[str, Any]]] = {
        sport: [] for sport in EXPECTED_SPORTS
    }
    core_count = 0
    diagnostic_count = 0
    for record in records:
        if not isinstance(record, Mapping):
            raise C16RealVideoManifestError("every record must be a mapping")
        video_id = record.get("video_id")
        sport, _ = _validate_video_id(video_id)
        if video_id in identities:
            raise C16RealVideoManifestError(f"duplicate video identity: {video_id}")
        identities.add(video_id)
        observed_by_sport[sport] += 1
        records_by_sport[sport].append(record)
        if record.get("coarse_theme") != sport:
            raise C16RealVideoManifestError(f"coarse theme mismatch for {video_id}")
        if record.get("sort_sha256") != real_video_sort_sha256(video_id):
            raise C16RealVideoManifestError(f"sort hash mismatch for {video_id}")
        if record.get("media_archive") != f"data/trainval/{sport}.tar":
            raise C16RealVideoManifestError(f"archive mapping mismatch for {video_id}")
        if record.get("media_member") != f"{video_id}.mp4":
            raise C16RealVideoManifestError(f"member mapping mismatch for {video_id}")
        partition = record.get("partition")
        if partition == "train_core":
            core_count += 1
        elif partition == "train_diagnostic":
            diagnostic_count += 1
        else:
            raise C16RealVideoManifestError(f"unknown partition for {video_id}")

    counts = manifest.get("counts")
    if not isinstance(counts, Mapping) or (
        counts.get("total") != len(records)
        or counts.get("train_core") != core_count
        or counts.get("train_diagnostic") != diagnostic_count
    ):
        raise C16RealVideoManifestError("manifest aggregate counts mismatch")

    for sport in EXPECTED_SPORTS:
        sport_records = records_by_sport[sport]
        expected_order = sorted(
            sport_records,
            key=lambda record: (record["sort_sha256"], record["video_id"]),
        )
        if sport_records != expected_order:
            raise C16RealVideoManifestError(f"record ordering changed for {sport}")
        diagnostic_boundary = math.ceil(
            len(sport_records) * REAL_VIDEO_DIAGNOSTIC_FRACTION
        )
        for expected_rank, record in enumerate(sport_records):
            if record.get("rank_within_sport") != expected_rank:
                raise C16RealVideoManifestError(f"rank changed for {record['video_id']}")
            expected_partition = (
                "train_diagnostic"
                if expected_rank < diagnostic_boundary
                else "train_core"
            )
            if record.get("partition") != expected_partition:
                raise C16RealVideoManifestError(
                    f"partition boundary changed for {record['video_id']}"
                )
        expected_sport_counts = {
            "total": len(sport_records),
            "train_diagnostic": diagnostic_boundary,
            "train_core": len(sport_records) - diagnostic_boundary,
        }
        if counts.get("per_sport", {}).get(sport) != expected_sport_counts:
            raise C16RealVideoManifestError(f"per-sport counts mismatch for {sport}")
    if enforce_official_counts and (
        len(records) != EXPECTED_TRAIN_VIDEOS
        or observed_by_sport != EXPECTED_TRAIN_VIDEOS_BY_SPORT
        or core_count != EXPECTED_CORE_VIDEOS
        or diagnostic_count != EXPECTED_DIAGNOSTIC_VIDEOS
    ):
        raise C16RealVideoManifestError("official MultiSports split counts mismatch")


def select_real_video_preflight_records(
    manifest: Mapping[str, Any],
) -> tuple[Mapping[str, Any], Mapping[str, Any]]:
    """Select the frozen two-video real preflight from train-core only."""

    verify_real_video_split_manifest(manifest)
    records = manifest["records"]
    selected: list[Mapping[str, Any]] = []
    for sport in sorted(EXPECTED_SPORTS)[:2]:
        candidates = [
            record
            for record in records
            if record["coarse_theme"] == sport and record["partition"] == "train_core"
        ]
        if not candidates:
            raise C16RealVideoManifestError(f"no train-core preflight candidate for {sport}")
        selected.append(min(candidates, key=lambda record: (record["sort_sha256"], record["video_id"])))
    return selected[0], selected[1]


def training_metadata_from_core_record(record: Mapping[str, Any]) -> Mapping[str, Any]:
    """Return the only record projection permitted to cross the model boundary."""

    if record.get("partition") != "train_core":
        raise C16RealVideoManifestError("only train-core records may enter model input")
    video_id = record.get("video_id")
    sport, _ = _validate_video_id(video_id)
    projected = {
        "video_id": video_id,
        "coarse_theme": sport,
        "media_archive": record.get("media_archive"),
        "media_member": record.get("media_member"),
    }
    if projected["media_archive"] != f"data/trainval/{sport}.tar" or projected[
        "media_member"
    ] != f"{video_id}.mp4":
        raise C16RealVideoManifestError("core record media mapping is invalid")
    assert_label_free_training_metadata(projected)
    return projected


def build_real_video_split_manifest_from_pinned(path: Path) -> Mapping[str, Any]:
    """Load the exact-hash trainval index and build the environment-neutral manifest."""

    dataset_index, digest = load_pinned_multisports_trainval(path)
    if digest != MULTISPORTS_TRAINVAL_SHA256:
        raise C16RealVideoManifestError("pinned dataset index digest changed")
    return build_real_video_split_manifest(dataset_index)
