from __future__ import annotations

from collections.abc import Iterator, Mapping
from copy import deepcopy
from hashlib import sha256
from typing import Any

import pytest

from c16_stad.real_video_manifest import (
    C16RealVideoManifestError,
    EXPECTED_CORE_VIDEOS,
    EXPECTED_DIAGNOSTIC_VIDEOS,
    EXPECTED_DIAGNOSTIC_VIDEOS_BY_SPORT,
    EXPECTED_TRAIN_VIDEOS_BY_SPORT,
    REAL_VIDEO_SPLIT_SALT,
    build_real_video_split_manifest,
    canonical_real_video_sha256,
    real_video_sort_sha256,
    select_real_video_preflight_records,
    training_metadata_from_core_record,
    verify_real_video_split_manifest,
)


class TrainOnlyPoisonMapping(Mapping[str, Any]):
    """Fail immediately if a builder touches anything except train_videos."""

    def __init__(self, train_videos: list[str]) -> None:
        self._train_videos = train_videos
        self.accessed: list[str] = []

    def __getitem__(self, key: str) -> Any:
        self.accessed.append(key)
        if key != "train_videos":
            raise AssertionError(f"forbidden dataset field read: {key}")
        return [self._train_videos]

    def __iter__(self) -> Iterator[str]:
        raise AssertionError("dataset index enumeration is forbidden")

    def __len__(self) -> int:
        raise AssertionError("dataset index length inspection is forbidden")


def _official_video_ids() -> list[str]:
    return [
        f"{sport}/video_{index:04d}"
        for sport, count in EXPECTED_TRAIN_VIDEOS_BY_SPORT.items()
        for index in range(count)
    ]


def _resign(manifest: dict[str, Any]) -> None:
    manifest.pop("manifest_sha256", None)
    manifest["manifest_sha256"] = canonical_real_video_sha256(manifest)


def test_manifest_is_label_blind_deterministic_and_has_frozen_counts() -> None:
    video_ids = _official_video_ids()
    guarded = TrainOnlyPoisonMapping(list(reversed(video_ids)))

    manifest = build_real_video_split_manifest(guarded)
    forward = build_real_video_split_manifest(TrainOnlyPoisonMapping(video_ids))

    assert guarded.accessed == ["train_videos"]
    assert manifest == forward
    assert manifest["counts"]["total"] == len(video_ids)
    assert manifest["counts"]["train_core"] == EXPECTED_CORE_VIDEOS == 1257
    assert manifest["counts"]["train_diagnostic"] == EXPECTED_DIAGNOSTIC_VIDEOS == 317
    assert manifest["policy"]["top_level_dataset_fields_read"] == ["train_videos"]
    assert manifest["policy"]["fine_action_labels_read"] is False
    assert manifest["policy"]["ground_truth_tubes_read"] is False

    for sport, expected_total in EXPECTED_TRAIN_VIDEOS_BY_SPORT.items():
        counts = manifest["counts"]["per_sport"][sport]
        assert counts["total"] == expected_total
        assert counts["train_diagnostic"] == EXPECTED_DIAGNOSTIC_VIDEOS_BY_SPORT[sport]
        assert counts["train_core"] == expected_total - counts["train_diagnostic"]


def test_hash_rule_media_mapping_and_partition_boundary_are_exact() -> None:
    manifest = build_real_video_split_manifest(TrainOnlyPoisonMapping(_official_video_ids()))
    records = manifest["records"]
    example = records[0]
    expected_hash = sha256(
        (REAL_VIDEO_SPLIT_SALT + example["video_id"]).encode("utf-8")
    ).hexdigest()
    assert real_video_sort_sha256(example["video_id"]) == expected_hash

    for sport in EXPECTED_TRAIN_VIDEOS_BY_SPORT:
        sport_records = [record for record in records if record["coarse_theme"] == sport]
        assert [record["rank_within_sport"] for record in sport_records] == list(
            range(len(sport_records))
        )
        assert [record["sort_sha256"] for record in sport_records] == sorted(
            record["sort_sha256"] for record in sport_records
        )
        boundary = EXPECTED_DIAGNOSTIC_VIDEOS_BY_SPORT[sport]
        assert all(
            record["partition"] == "train_diagnostic" for record in sport_records[:boundary]
        )
        assert all(record["partition"] == "train_core" for record in sport_records[boundary:])
        for record in sport_records:
            assert record["media_archive"] == f"data/trainval/{sport}.tar"
            assert record["media_member"] == f"{record['video_id']}.mp4"


def test_preflight_is_lowest_hash_core_video_from_first_two_sports() -> None:
    manifest = build_real_video_split_manifest(TrainOnlyPoisonMapping(_official_video_ids()))
    selected = select_real_video_preflight_records(manifest)

    assert [record["coarse_theme"] for record in selected] == [
        "aerobic_gymnastics",
        "basketball",
    ]
    for record in selected:
        assert record["partition"] == "train_core"
        same_sport_core = [
            candidate
            for candidate in manifest["records"]
            if candidate["coarse_theme"] == record["coarse_theme"]
            and candidate["partition"] == "train_core"
        ]
        assert record["sort_sha256"] == min(
            candidate["sort_sha256"] for candidate in same_sport_core
        )
        assert training_metadata_from_core_record(record) == {
            "video_id": record["video_id"],
            "coarse_theme": record["coarse_theme"],
            "media_archive": record["media_archive"],
            "media_member": record["media_member"],
        }


def test_diagnostic_record_cannot_cross_model_boundary() -> None:
    manifest = build_real_video_split_manifest(TrainOnlyPoisonMapping(_official_video_ids()))
    diagnostic = next(
        record for record in manifest["records"] if record["partition"] == "train_diagnostic"
    )
    with pytest.raises(C16RealVideoManifestError, match="only train-core"):
        training_metadata_from_core_record(diagnostic)


def test_verifier_rejects_digest_and_partition_tampering() -> None:
    manifest = dict(
        build_real_video_split_manifest(TrainOnlyPoisonMapping(_official_video_ids()))
    )
    broken_digest = deepcopy(manifest)
    broken_digest["records"][0]["media_member"] = "wrong.mp4"
    with pytest.raises(C16RealVideoManifestError, match="SHA-256"):
        verify_real_video_split_manifest(broken_digest)

    broken_partition = deepcopy(manifest)
    sport_records = [
        record
        for record in broken_partition["records"]
        if record["coarse_theme"] == "basketball"
    ]
    boundary = EXPECTED_DIAGNOSTIC_VIDEOS_BY_SPORT["basketball"]
    sport_records[boundary - 1]["partition"] = "train_core"
    sport_records[boundary]["partition"] = "train_diagnostic"
    _resign(broken_partition)
    with pytest.raises(C16RealVideoManifestError, match="partition boundary"):
        verify_real_video_split_manifest(broken_partition)


def test_duplicate_training_identity_fails_closed() -> None:
    video_ids = _official_video_ids()
    video_ids[-1] = video_ids[0]
    with pytest.raises(C16RealVideoManifestError, match="identity/count"):
        build_real_video_split_manifest(TrainOnlyPoisonMapping(video_ids))
