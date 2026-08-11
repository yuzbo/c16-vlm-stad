from __future__ import annotations

import math

import pytest

from c16_stad.contract import (
    ActionStatus,
    C16ContractError,
    EventSet,
    EventSlot,
    NULL_ACTOR_ID,
    TimeInterval,
    TubeControlPoint,
    event_token_strings,
)


def _statuses(
    *, happened: float = 0.7, attempted: float = 0.1,
    incomplete: float = 0.1, absent: float = 0.1,
) -> tuple[tuple[ActionStatus, float], ...]:
    return (
        (ActionStatus.HAPPENED, happened),
        (ActionStatus.ATTEMPTED, attempted),
        (ActionStatus.INCOMPLETE, incomplete),
        (ActionStatus.ABSENT, absent),
    )


def _event(slot_id: str = "event-00") -> EventSlot:
    return EventSlot(
        slot_id=slot_id,
        p_exist=0.8,
        p_null=0.2,
        actor_track_distribution=(("track-1", 0.9), (NULL_ACTOR_ID, 0.1)),
        interval=TimeInterval(0.0, 1.0),
        tube_control_points=(
            TubeControlPoint(0.0, 0.1, 0.2, 0.3, 0.5),
            TubeControlPoint(1.0, 0.2, 0.2, 0.4, 0.5),
        ),
        semantic_embedding=(1.0, 0.0),
        status_distribution=_statuses(),
        confidence=0.75,
        evidence_pointers=("window-0:frame-0",),
        optional_open_description="the actor completes an action",
    )


def _event_set(*slots: EventSlot) -> EventSet:
    return EventSet(
        video_id="basketball/v1",
        coarse_theme="a basketball game",
        slots=slots or (_event(),),
        source_window_ids=("window-1", "window-0"),
        model_revision="Qwen3-VL-8B-Instruct@unfrozen-g5",
        track_artifact_sha256="a" * 64,
        config_sha256="b" * 64,
    )


def test_event_set_round_trip_and_digest_are_canonical() -> None:
    original = _event_set(_event("event-01"), _event("event-00"))
    restored = EventSet.from_mapping(original.to_mapping())

    assert restored == EventSet.from_mapping(restored.to_mapping())
    assert restored.canonical_sha256() == original.canonical_sha256()
    assert [slot["slot_id"] for slot in original.to_mapping()["slots"]] == [
        "event-00",
        "event-01",
    ]
    assert original.to_mapping()["source_window_ids"] == ["window-0", "window-1"]


def test_event_token_names_are_unique_and_frozen() -> None:
    assert event_token_strings(3) == (
        "<|event_00|>",
        "<|event_01|>",
        "<|event_02|>",
    )
    assert len(set(event_token_strings(1000))) == 1000
    with pytest.raises(C16ContractError, match="count"):
        event_token_strings(0)
    with pytest.raises(C16ContractError, match="count"):
        event_token_strings(True)


def test_probabilities_and_semantic_values_fail_closed() -> None:
    with pytest.raises(C16ContractError, match="sum to 1"):
        EventSlot(
            **{
                **_event().__dict__,
                "p_exist": 0.8,
                "p_null": 0.3,
            }
        )
    with pytest.raises(C16ContractError, match="finite"):
        EventSlot(
            **{
                **_event().__dict__,
                "semantic_embedding": (math.nan, 0.0),
            }
        )
    with pytest.raises(C16ContractError, match="duplicate key"):
        EventSlot(
            **{
                **_event().__dict__,
                "actor_track_distribution": (
                    ("track-1", 0.5),
                    ("track-1", 0.4),
                    (NULL_ACTOR_ID, 0.1),
                ),
            }
        )


def test_interval_and_atomic_tube_are_jointly_validated() -> None:
    with pytest.raises(C16ContractError, match="first control point"):
        EventSlot(
            **{
                **_event().__dict__,
                "tube_control_points": (
                    TubeControlPoint(0.1, 0.1, 0.2, 0.3, 0.5),
                    TubeControlPoint(1.0, 0.2, 0.2, 0.4, 0.5),
                ),
            }
        )
    with pytest.raises(C16ContractError, match="normalized"):
        TubeControlPoint(0.0, -0.1, 0.2, 0.3, 0.5)
    with pytest.raises(C16ContractError, match="x2 > x1"):
        TubeControlPoint(0.0, 0.3, 0.2, 0.3, 0.5)


def test_fully_null_slot_has_no_geometry_and_absent_status() -> None:
    null_slot = EventSlot(
        slot_id="event-null",
        p_exist=0.0,
        p_null=1.0,
        actor_track_distribution=((NULL_ACTOR_ID, 1.0),),
        interval=None,
        tube_control_points=(),
        semantic_embedding=(0.1, 0.1),
        status_distribution=_statuses(
            happened=0.0, attempted=0.0, incomplete=0.0, absent=1.0
        ),
        confidence=1.0,
    )
    assert null_slot.interval is None

    with pytest.raises(C16ContractError, match="fully null"):
        EventSlot(
            **{
                **null_slot.__dict__,
                "p_exist": 0.1,
                "p_null": 0.9,
            }
        )


def test_event_set_rejects_duplicate_slots_and_unpinned_hashes() -> None:
    with pytest.raises(C16ContractError, match="slot IDs"):
        _event_set(_event(), _event())
    with pytest.raises(C16ContractError, match="track_artifact_sha256"):
        EventSet(
            **{
                **_event_set().__dict__,
                "track_artifact_sha256": "not-pinned",
            }
        )
