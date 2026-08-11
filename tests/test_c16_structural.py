from __future__ import annotations

import math

import pytest

from c16_stad.structural import (
    C16StructuralError,
    EventTokenContract,
    assert_finite_nonzero,
    canonical_structural_sha256,
    cosine_distance,
    gather_event_hidden_states,
    locate_event_token_positions,
    locate_final_video_end_positions,
)


def _contract() -> EventTokenContract:
    return EventTokenContract(
        token_strings=("<|event_00|>", "<|event_01|>"),
        token_ids=(100, 101),
    )


def test_event_tokens_are_unique_active_ordered_and_after_video() -> None:
    positions = locate_event_token_positions(
        [[1, 2, 9, 100, 101, 3, 0], [0, 1, 9, 4, 100, 101, 3]],
        [[1, 1, 1, 1, 1, 1, 0], [0, 1, 1, 1, 1, 1, 1]],
        _contract(),
        video_end_positions=(2, 2),
        sequence_end_positions=(5, 6),
    )
    assert positions == ((3, 4), (4, 5))


def test_multiple_processor_visual_blocks_use_the_final_active_boundary() -> None:
    ids = [[10, 20, 21, 11, 7, 10, 21, 11, 100, 101, 3]]
    mask = [[1] * len(ids[0])]
    assert locate_final_video_end_positions(
        ids,
        mask,
        vision_start_token_id=10,
        vision_end_token_id=11,
    ) == (7,)
    assert locate_event_token_positions(
        ids,
        mask,
        _contract(),
        video_end_positions=(7,),
        sequence_end_positions=(10,),
    ) == ((8, 9),)


@pytest.mark.parametrize(
    "ids",
    [
        [[1, 2, 3]],
        [[10, 20, 3]],
        [[11, 10, 11, 3]],
        [[10, 10, 11, 11, 3]],
    ],
)
def test_invalid_processor_visual_blocks_fail_closed(ids: list[list[int]]) -> None:
    with pytest.raises(C16StructuralError, match="visual block"):
        locate_final_video_end_positions(
            ids,
            [[1] * len(ids[0])],
            vision_start_token_id=10,
            vision_end_token_id=11,
        )


@pytest.mark.parametrize(
    ("ids", "mask", "video_end", "sequence_end", "match"),
    [
        ([[1, 9, 100, 3]], [[1, 1, 1, 1]], (1,), (3,), "exactly once"),
        ([[1, 9, 100, 100, 101, 3]], [[1, 1, 1, 1, 1, 1]], (1,), (5,), "exactly once"),
        ([[1, 9, 100, 101, 3]], [[1, 1, 1, 0, 1]], (1,), (4,), "padding"),
        ([[1, 100, 9, 101, 3]], [[1, 1, 1, 1, 1]], (2,), (4,), "follow the video"),
        ([[1, 9, 101, 100, 3]], [[1, 1, 1, 1, 1]], (1,), (4,), "frozen order"),
        ([[1, 9, 3, 100, 101]], [[1, 1, 1, 1, 1]], (1,), (2,), "precede the sequence end"),
    ],
)
def test_invalid_event_token_layouts_fail_closed(
    ids: list[list[int]],
    mask: list[list[int]],
    video_end: tuple[int, ...],
    sequence_end: tuple[int, ...],
    match: str,
) -> None:
    with pytest.raises(C16StructuralError, match=match):
        locate_event_token_positions(
            ids,
            mask,
            _contract(),
            video_end_positions=video_end,
            sequence_end_positions=sequence_end,
        )


def test_hidden_gather_is_finite_and_dimension_checked() -> None:
    hidden = [
        [
            [0.0, 0.0],
            [1.0, 0.0],
            [0.0, 1.0],
        ]
    ]
    assert gather_event_hidden_states(hidden, ((1, 2),)) == (
        ((1.0, 0.0), (0.0, 1.0)),
    )
    with pytest.raises(C16StructuralError, match="non-finite"):
        gather_event_hidden_states([[[0.0], [math.nan]]], ((1,),))


def test_contract_names_sensitivity_and_digests_are_fail_closed() -> None:
    with pytest.raises(C16StructuralError, match="frozen"):
        EventTokenContract(("<event>",), (100,))
    assert cosine_distance((1.0, 0.0), (0.0, 1.0)) == pytest.approx(1.0)
    assert_finite_nonzero(0.25, "gradient")
    with pytest.raises(C16StructuralError, match="non-zero"):
        assert_finite_nonzero(0.0, "gradient")
    assert canonical_structural_sha256({"a": 1, "b": 2}) == canonical_structural_sha256(
        {"b": 2, "a": 1}
    )
