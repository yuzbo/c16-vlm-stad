"""Dependency-light contracts for the C16 Qwen event-token smoke test."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
import math
from typing import Any, Mapping, Sequence

from .contract import C16ContractError, event_token_strings


STRUCTURAL_SMOKE_SCHEMA_VERSION = "c16.qwen-event-token-smoke.v1"


class C16StructuralError(C16ContractError):
    """Raised when a model-facing event-token invariant fails closed."""


def _rows(value: Any, label: str) -> list[list[Any]]:
    if hasattr(value, "tolist"):
        value = value.tolist()
    if not isinstance(value, (list, tuple)) or not value:
        raise C16StructuralError(f"{label} must contain at least one row")
    rows: list[list[Any]] = []
    for raw_row in value:
        if hasattr(raw_row, "tolist"):
            raw_row = raw_row.tolist()
        if not isinstance(raw_row, (list, tuple)):
            raise C16StructuralError(f"{label} rows must be sequences")
        rows.append(list(raw_row))
    width = len(rows[0])
    if width <= 0 or any(len(row) != width for row in rows):
        raise C16StructuralError(f"{label} must be a non-empty rectangle")
    return rows


@dataclass(frozen=True)
class EventTokenContract:
    """Bind the frozen textual tokens to exact tokenizer IDs."""

    token_strings: tuple[str, ...]
    token_ids: tuple[int, ...]

    def __post_init__(self) -> None:
        if not self.token_strings or len(self.token_strings) != len(self.token_ids):
            raise C16StructuralError("event token strings/IDs must be non-empty and aligned")
        if self.token_strings != event_token_strings(len(self.token_strings)):
            raise C16StructuralError("event token strings do not match the frozen contract")
        if any(
            not isinstance(token_id, int) or isinstance(token_id, bool) or token_id < 0
            for token_id in self.token_ids
        ):
            raise C16StructuralError("event token IDs must be non-negative integers")
        if len(set(self.token_ids)) != len(self.token_ids):
            raise C16StructuralError("event token IDs must be unique")

    def to_mapping(self) -> Mapping[str, Any]:
        return {
            "token_strings": list(self.token_strings),
            "token_ids": list(self.token_ids),
        }


def locate_final_video_end_positions(
    input_ids: Any,
    attention_mask: Any,
    *,
    vision_start_token_id: int,
    vision_end_token_id: int,
) -> tuple[int, ...]:
    """Return the final active visual boundary for each processor output row.

    Qwen3-VL may expand one logical video into multiple timestamped visual
    blocks.  The executable contract therefore validates a non-empty,
    balanced, non-overlapping sequence of visual start/end markers instead of
    assuming that one input video produces exactly one ``vision_end`` token.
    """

    if (
        not isinstance(vision_start_token_id, int)
        or isinstance(vision_start_token_id, bool)
        or vision_start_token_id < 0
        or not isinstance(vision_end_token_id, int)
        or isinstance(vision_end_token_id, bool)
        or vision_end_token_id < 0
        or vision_start_token_id == vision_end_token_id
    ):
        raise C16StructuralError("vision marker token IDs must be distinct non-negative integers")
    ids = _rows(input_ids, "input_ids")
    masks = _rows(attention_mask, "attention_mask")
    if len(ids) != len(masks) or any(len(left) != len(right) for left, right in zip(ids, masks)):
        raise C16StructuralError("input IDs and attention mask shapes differ")

    boundaries: list[int] = []
    for sample_index, (row, mask) in enumerate(zip(ids, masks)):
        if any(value not in (0, 1, False, True) for value in mask):
            raise C16StructuralError("attention mask must be binary")
        markers = [
            (index, "start" if value == vision_start_token_id else "end")
            for index, value in enumerate(row)
            if bool(mask[index]) and value in {vision_start_token_id, vision_end_token_id}
        ]
        if not markers:
            raise C16StructuralError(
                f"sample {sample_index} contains no active visual block"
            )
        expected = "start"
        end_positions: list[int] = []
        for position, marker in markers:
            if marker != expected:
                raise C16StructuralError(
                    f"sample {sample_index} has unbalanced or overlapping visual blocks"
                )
            if marker == "end":
                end_positions.append(position)
            expected = "end" if marker == "start" else "start"
        if expected != "start" or not end_positions:
            raise C16StructuralError(
                f"sample {sample_index} has an unterminated visual block"
            )
        boundaries.append(end_positions[-1])
    return tuple(boundaries)


def locate_event_token_positions(
    input_ids: Any,
    attention_mask: Any,
    contract: EventTokenContract,
    *,
    video_end_positions: Sequence[int],
    sequence_end_positions: Sequence[int],
) -> tuple[tuple[int, ...], ...]:
    """Locate exactly one active occurrence of each event token in every sample.

    All event tokens must appear in contract order and strictly after the final
    visual token and before the active sequence terminator.  Tokens hidden in
    padding are rejected rather than ignored.
    """

    ids = _rows(input_ids, "input_ids")
    masks = _rows(attention_mask, "attention_mask")
    if len(ids) != len(masks) or any(len(left) != len(right) for left, right in zip(ids, masks)):
        raise C16StructuralError("input IDs and attention mask shapes differ")
    if (
        len(video_end_positions) != len(ids)
        or len(sequence_end_positions) != len(ids)
    ):
        raise C16StructuralError("video/sequence end positions do not match the batch")

    result: list[tuple[int, ...]] = []
    for sample_index, (row, mask, raw_video_end, raw_sequence_end) in enumerate(
        zip(ids, masks, video_end_positions, sequence_end_positions)
    ):
        if any(value not in (0, 1, False, True) for value in mask):
            raise C16StructuralError("attention mask must be binary")
        if (
            not isinstance(raw_video_end, int)
            or isinstance(raw_video_end, bool)
            or raw_video_end < 0
            or raw_video_end >= len(row)
            or not bool(mask[raw_video_end])
        ):
            raise C16StructuralError(f"invalid video end position for sample {sample_index}")
        if (
            not isinstance(raw_sequence_end, int)
            or isinstance(raw_sequence_end, bool)
            or raw_sequence_end <= raw_video_end
            or raw_sequence_end >= len(row)
            or not bool(mask[raw_sequence_end])
        ):
            raise C16StructuralError(
                f"invalid sequence end position for sample {sample_index}"
            )
        positions: list[int] = []
        for token_id in contract.token_ids:
            occurrences = [index for index, value in enumerate(row) if value == token_id]
            if len(occurrences) != 1:
                raise C16StructuralError(
                    f"event token {token_id} must occur exactly once in sample {sample_index}"
                )
            position = occurrences[0]
            if not bool(mask[position]):
                raise C16StructuralError("event token occurs in padding")
            if position <= raw_video_end:
                raise C16StructuralError("event token does not follow the video")
            if position >= raw_sequence_end:
                raise C16StructuralError("event token does not precede the sequence end")
            positions.append(position)
        if positions != sorted(positions):
            raise C16StructuralError("event tokens do not follow the frozen order")
        result.append(tuple(positions))
    return tuple(result)


def gather_event_hidden_states(
    hidden_states: Any,
    positions: Sequence[Sequence[int]],
) -> tuple[tuple[tuple[float, ...], ...], ...]:
    """Gather finite last-layer vectors using validated per-sample positions."""

    batches = _rows(hidden_states, "hidden_states")
    if len(batches) != len(positions):
        raise C16StructuralError("hidden-state batch and position batch differ")
    output: list[tuple[tuple[float, ...], ...]] = []
    expected_dimension: int | None = None
    for batch_index, (sequence, sample_positions) in enumerate(zip(batches, positions)):
        gathered: list[tuple[float, ...]] = []
        for position in sample_positions:
            if (
                not isinstance(position, int)
                or isinstance(position, bool)
                or position < 0
                or position >= len(sequence)
            ):
                raise C16StructuralError("event hidden-state position is out of bounds")
            raw_vector = sequence[position]
            if hasattr(raw_vector, "tolist"):
                raw_vector = raw_vector.tolist()
            if not isinstance(raw_vector, (list, tuple)) or not raw_vector:
                raise C16StructuralError("event hidden state must be a non-empty vector")
            vector = tuple(float(value) for value in raw_vector)
            if any(not math.isfinite(value) for value in vector):
                raise C16StructuralError("event hidden state contains non-finite values")
            if expected_dimension is None:
                expected_dimension = len(vector)
            if len(vector) != expected_dimension:
                raise C16StructuralError("event hidden-state dimensions differ")
            gathered.append(vector)
        if not gathered:
            raise C16StructuralError(f"sample {batch_index} has no event hidden states")
        output.append(tuple(gathered))
    return tuple(output)


def cosine_distance(left: Sequence[float], right: Sequence[float]) -> float:
    """Return a finite cosine distance for one structural sensitivity control."""

    if len(left) != len(right) or not left:
        raise C16StructuralError("cosine inputs must have the same non-zero dimension")
    left_values = [float(value) for value in left]
    right_values = [float(value) for value in right]
    if any(not math.isfinite(value) for value in left_values + right_values):
        raise C16StructuralError("cosine inputs must be finite")
    left_norm = math.sqrt(sum(value * value for value in left_values))
    right_norm = math.sqrt(sum(value * value for value in right_values))
    if left_norm <= 0.0 or right_norm <= 0.0:
        raise C16StructuralError("cosine inputs must have non-zero norm")
    similarity = sum(a * b for a, b in zip(left_values, right_values)) / (
        left_norm * right_norm
    )
    return 1.0 - max(-1.0, min(1.0, similarity))


def assert_finite_nonzero(value: float, label: str) -> float:
    """Validate a gradient norm or sensitivity statistic."""

    normalized = float(value)
    if not math.isfinite(normalized) or normalized <= 0.0:
        raise C16StructuralError(f"{label} must be finite and non-zero")
    return normalized


def canonical_structural_sha256(payload: Mapping[str, Any]) -> str:
    """Hash one structural evidence payload before adding its digest field."""

    encoded = json.dumps(
        payload, ensure_ascii=False, separators=(",", ":"), sort_keys=True
    ).encode("utf-8")
    return sha256(encoded).hexdigest()
