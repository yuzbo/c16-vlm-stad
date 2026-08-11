from __future__ import annotations

from copy import deepcopy

import numpy as np
import pytest

import c16_stad.problem_audit as audit


def _tube(start: int, end: int, offset: float = 0.0) -> np.ndarray:
    frames = np.arange(start, end + 1, dtype=np.float64)
    boxes = np.column_stack(
        (
            np.full_like(frames, 10.0 + offset),
            np.full_like(frames, 20.0),
            np.full_like(frames, 30.0 + offset),
            np.full_like(frames, 40.0),
        )
    )
    return np.column_stack((frames, boxes))


def _synthetic() -> dict[str, object]:
    sports = audit.EXPECTED_SPORTS
    train: list[str] = []
    validation: list[str] = []
    gttubes: dict[str, object] = {}
    nframes: dict[str, int] = {}
    resolution: dict[str, list[int]] = {}
    for sport_index, sport in enumerate(sports):
        left = f"{sport}/train-{sport_index}-a"
        right = f"{sport}/train-{sport_index}-b"
        held = f"{sport}/val-{sport_index}"
        train.extend((left, right))
        validation.append(held)
        gttubes[left] = {0: [_tube(1, 3)]}
        gttubes[right] = {0: [_tube(2, 5)], 1: [_tube(4, 7, 2.0)]}
        gttubes[held] = {0: [_tube(1, 2)]}
        for video in (left, right, held):
            nframes[video] = 8
            resolution[video] = [64, 64]
    return {
        "labels": [f"action-{index}" for index in range(audit.EXPECTED_LABELS)],
        "train_videos": [train],
        "test_videos": [validation],
        "gttubes": gttubes,
        "nframes": nframes,
        "resolution": resolution,
    }


def _patch_counts(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(audit, "EXPECTED_TRAIN_VIDEOS", 8)
    monkeypatch.setattr(audit, "EXPECTED_VALIDATION_VIDEOS", 4)
    monkeypatch.setattr(audit, "EXPECTED_ANNOTATED_VIDEOS", 12)


def test_train_only_aggregate_proves_theme_underdetermination(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_counts(monkeypatch)
    result = audit.summarize_training_annotations(_synthetic())

    assert result["status"] == "PASS_THEME_ONLY_UNDERDETERMINATION"
    assert all(result["gates"].values())
    assert result["policy"]["validation_ground_truth_values_iterated"] is False
    assert result["policy"]["artifact_forbidden_for_training"] is True
    assert result["train_summary"]["theme_only_exact_action_set_accuracy_ceiling"] == 0.5
    assert result["themes"]["basketball"]["unique_action_sets"] == 2


def test_validation_values_are_not_needed_for_train_summary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_counts(monkeypatch)
    left = _synthetic()
    right = deepcopy(left)
    for video in right["test_videos"][0]:
        right["gttubes"][video] = {65: [_tube(1, 8), _tube(1, 8, 4.0)]}

    assert audit.summarize_training_annotations(left) == audit.summarize_training_annotations(
        right
    )


def test_split_overlap_and_noncontiguous_tubes_fail_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _patch_counts(monkeypatch)
    overlap = _synthetic()
    overlap["test_videos"][0][0] = overlap["train_videos"][0][0]
    with pytest.raises(audit.C16ProblemAuditError, match="overlap"):
        audit.summarize_training_annotations(overlap)

    invalid = _synthetic()
    video = invalid["train_videos"][0][0]
    invalid["gttubes"][video] = {0: [_tube(1, 3)[[0, 2]]]}
    with pytest.raises(audit.C16ProblemAuditError, match="non-contiguous"):
        audit.summarize_training_annotations(invalid)


def test_canonical_digest_is_order_independent() -> None:
    assert audit.canonical_sha256({"a": 1, "b": 2}) == audit.canonical_sha256(
        {"b": 2, "a": 1}
    )
