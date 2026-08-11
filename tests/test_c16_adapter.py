from __future__ import annotations

import math

import pytest

from c16_stad.adapter import (
    AdapterConfig,
    CoordinateSpace,
    OntologyEntry,
    VideoMetadata,
    adapt_event_set,
    canonical_prediction_sha256,
    materialize_multisports_evaluator_payloads,
    to_official_frame_rows,
    to_official_video_records,
)
from c16_stad.contract import (
    ActionStatus,
    C16ContractError,
    EventSet,
    EventSlot,
    NULL_ACTOR_ID,
    TimeInterval,
    TubeControlPoint,
)


def _slot(
    *,
    description: str | None = "an actor completes the event",
    actor_distribution: tuple[tuple[str, float], ...] | None = None,
) -> EventSlot:
    return EventSlot(
        slot_id="event-00",
        p_exist=0.8,
        p_null=0.2,
        actor_track_distribution=actor_distribution
        or (("track-1", 0.9), (NULL_ACTOR_ID, 0.1)),
        interval=TimeInterval(0.0, 1.0),
        tube_control_points=(
            TubeControlPoint(0.0, 0.1, 0.2, 0.3, 0.5),
            TubeControlPoint(1.0, 0.2, 0.2, 0.4, 0.5),
        ),
        semantic_embedding=(1.0, 0.0),
        status_distribution=(
            (ActionStatus.HAPPENED, 0.5),
            (ActionStatus.ATTEMPTED, 0.2),
            (ActionStatus.INCOMPLETE, 0.2),
            (ActionStatus.ABSENT, 0.1),
        ),
        confidence=0.9,
        evidence_pointers=("window-0:frame-0",),
        optional_open_description=description,
    )


def _event_set(slot: EventSlot | None = None) -> EventSet:
    return EventSet(
        video_id="basketball/v1",
        coarse_theme="a basketball game",
        slots=(slot or _slot(),),
        source_window_ids=("window-0",),
        model_revision="Qwen3-VL-8B-Instruct@unfrozen-g5",
        track_artifact_sha256="a" * 64,
        config_sha256="b" * 64,
    )


def _ontology() -> tuple[OntologyEntry, ...]:
    return (
        OntologyEntry(0, "class-a", (1.0, 0.0)),
        OntologyEntry(1, "class-b", (0.0, 1.0)),
    )


def _video() -> VideoMetadata:
    return VideoMetadata(
        video_id="basketball/v1",
        official_video_index=7,
        fps=2.0,
        frame_count=3,
        width=100,
        height=50,
        frame_index_base=0,
    )


def _config(space: CoordinateSpace = CoordinateSpace.NORMALIZED) -> AdapterConfig:
    return AdapterConfig(
        temperature=1.0,
        score_threshold=0.1,
        output_coordinate_space=space,
    )


def test_score_formula_and_atomic_interpolation_are_deterministic() -> None:
    first = adapt_event_set(_event_set(), _ontology(), _video(), _config())
    second = adapt_event_set(_event_set(), _ontology(), _video(), _config())

    assert first == second
    assert canonical_prediction_sha256(first) == canonical_prediction_sha256(second)
    assert len(first) == 2
    expected_class_a = 0.8 * 0.5 * (math.e / (math.e + 1.0))
    expected_class_b = 0.8 * 0.5 * (1.0 / (math.e + 1.0))
    assert first[0].score == pytest.approx(expected_class_a)
    assert first[1].score == pytest.approx(expected_class_b)
    assert [box.frame_index for box in first[0].trajectory] == [0, 1, 2]
    assert first[0].trajectory[1].x1 == pytest.approx(0.15)
    assert first[0].trajectory[1].x2 == pytest.approx(0.35)


def test_adapter_emits_pinned_official_row_shapes() -> None:
    predictions = adapt_event_set(_event_set(), _ontology(), _video(), _config())
    frame_rows = to_official_frame_rows(predictions)
    video_records = to_official_video_records(predictions, class_count=2)

    assert len(frame_rows) == 6
    assert all(len(row) == 8 for row in frame_rows)
    assert frame_rows[0][:4] == pytest.approx(
        (7, 0, 0, predictions[0].score)
    )
    assert len(video_records) == 2
    assert len(video_records[0]) == 1
    video_id, score, tube = video_records[0][0]
    assert video_id == "basketball/v1"
    assert score == pytest.approx(predictions[0].score)
    assert len(tube) == 3
    assert all(len(row) == 5 for row in tube)

    frame_payload, video_payload = materialize_multisports_evaluator_payloads(
        predictions, class_count=2
    )
    assert frame_payload.shape == (6, 8)
    assert frame_payload.dtype.kind == "f"
    assert len(video_payload) == 2
    assert video_payload[0][0][2].shape == (3, 5)


def test_pixel_conversion_is_explicit_and_uses_video_metadata() -> None:
    predictions = adapt_event_set(
        _event_set(), _ontology(), _video(), _config(CoordinateSpace.PIXELS)
    )
    middle = predictions[0].trajectory[1]
    assert (middle.x1, middle.y1, middle.x2, middle.y2) == pytest.approx(
        (15.0, 10.0, 35.0, 25.0)
    )


def test_auxiliary_description_cannot_change_primary_official_rows() -> None:
    with_description = adapt_event_set(
        _event_set(_slot(description="open description")),
        _ontology(),
        _video(),
        _config(),
    )
    without_description = adapt_event_set(
        _event_set(_slot(description=None)),
        _ontology(),
        _video(),
        _config(),
    )
    assert to_official_frame_rows(with_description) == to_official_frame_rows(
        without_description
    )
    assert to_official_video_records(
        with_description, class_count=2
    ) == to_official_video_records(without_description, class_count=2)


def test_null_actor_and_malformed_ontology_fail_closed() -> None:
    null_actor = _slot(
        actor_distribution=((NULL_ACTOR_ID, 0.6), ("track-1", 0.4))
    )
    assert adapt_event_set(
        _event_set(null_actor), _ontology(), _video(), _config()
    ) == ()

    no_completed_action = EventSlot(
        **{
            **_slot().__dict__,
            "status_distribution": (
                (ActionStatus.HAPPENED, 0.0),
                (ActionStatus.ATTEMPTED, 1.0),
                (ActionStatus.INCOMPLETE, 0.0),
                (ActionStatus.ABSENT, 0.0),
            ),
        }
    )
    assert adapt_event_set(
        _event_set(no_completed_action),
        _ontology(),
        _video(),
        AdapterConfig(1.0, 0.0, CoordinateSpace.NORMALIZED),
    ) == ()

    with pytest.raises(C16ContractError, match="contiguous"):
        adapt_event_set(
            _event_set(),
            (OntologyEntry(1, "class-b", (0.0, 1.0)),),
            _video(),
            _config(),
        )
    with pytest.raises(C16ContractError, match="dimension"):
        adapt_event_set(
            _event_set(),
            (OntologyEntry(0, "class-a", (1.0, 0.0, 0.0)),),
            _video(),
            _config(),
        )
