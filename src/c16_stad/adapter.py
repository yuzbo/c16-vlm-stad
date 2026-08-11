"""Deterministic C16 event-set to STAD prediction adapter.

The returned Python tuples mirror the pinned MultiSports evaluator shapes but
are not pickled here.  Evaluator I/O and an official round-trip remain gated by
R0B-02/R018; this module is a CPU-only, ground-truth-free contract scaffold.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from hashlib import sha256
import json
import math
from typing import Any, Iterable, Sequence

from .contract import (
    ActionStatus,
    C16ContractError,
    EventSet,
    EventSlot,
    NULL_ACTOR_ID,
    TubeControlPoint,
)


class CoordinateSpace(str, Enum):
    NORMALIZED = "normalized"
    PIXELS = "pixels"


def _finite(value: float, field: str) -> float:
    value = float(value)
    if not math.isfinite(value):
        raise C16ContractError(f"{field} must be finite, got {value!r}")
    return value


def _probability(value: float, field: str) -> float:
    value = _finite(value, field)
    if not 0.0 <= value <= 1.0:
        raise C16ContractError(f"{field} must be in [0, 1]")
    return value


@dataclass(frozen=True)
class OntologyEntry:
    class_id: int
    name: str
    embedding: tuple[float, ...]

    def __post_init__(self) -> None:
        if self.class_id < 0 or not self.name.strip():
            raise C16ContractError("ontology class_id must be non-negative and name non-empty")
        if not self.embedding:
            raise C16ContractError("ontology embedding must be non-empty")
        squared_norm = 0.0
        for index, value in enumerate(self.embedding):
            finite = _finite(value, f"ontology[{self.class_id}].embedding[{index}]")
            squared_norm += finite * finite
        if squared_norm == 0.0:
            raise C16ContractError("ontology embedding must have non-zero norm")


@dataclass(frozen=True)
class VideoMetadata:
    video_id: str
    official_video_index: int
    fps: float
    frame_count: int
    width: int
    height: int
    frame_index_base: int = 0

    def __post_init__(self) -> None:
        if not self.video_id:
            raise C16ContractError("video_id must be non-empty")
        if self.official_video_index < 0:
            raise C16ContractError("official_video_index must be non-negative")
        fps = _finite(self.fps, "video.fps")
        if fps <= 0.0:
            raise C16ContractError("video.fps must be positive")
        if self.frame_count <= 0 or self.width <= 0 or self.height <= 0:
            raise C16ContractError("frame_count, width and height must be positive")
        if self.frame_index_base not in {0, 1}:
            raise C16ContractError("frame_index_base must be 0 or 1")


@dataclass(frozen=True)
class AdapterConfig:
    temperature: float
    score_threshold: float
    output_coordinate_space: CoordinateSpace

    def __post_init__(self) -> None:
        temperature = _finite(self.temperature, "adapter.temperature")
        if temperature <= 0.0:
            raise C16ContractError("adapter.temperature must be positive")
        _probability(self.score_threshold, "adapter.score_threshold")
        if not isinstance(self.output_coordinate_space, CoordinateSpace):
            raise C16ContractError(
                "output_coordinate_space must be a CoordinateSpace"
            )

    def to_mapping(self) -> dict[str, Any]:
        return {
            "temperature": self.temperature,
            "score_threshold": self.score_threshold,
            "output_coordinate_space": self.output_coordinate_space.value,
        }

    def canonical_sha256(self) -> str:
        payload = json.dumps(
            self.to_mapping(), sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
        return sha256(payload).hexdigest()


@dataclass(frozen=True)
class FrameBox:
    frame_index: int
    x1: float
    y1: float
    x2: float
    y2: float

    def __post_init__(self) -> None:
        if self.frame_index < 0:
            raise C16ContractError("frame_index must be non-negative")
        coordinates = tuple(
            _finite(value, field)
            for value, field in (
                (self.x1, "frame_box.x1"),
                (self.y1, "frame_box.y1"),
                (self.x2, "frame_box.x2"),
                (self.y2, "frame_box.y2"),
            )
        )
        if coordinates[2] <= coordinates[0] or coordinates[3] <= coordinates[1]:
            raise C16ContractError("frame box must satisfy x2 > x1 and y2 > y1")

    def to_tube_row(self) -> tuple[float, float, float, float, float]:
        return (self.frame_index, self.x1, self.y1, self.x2, self.y2)


@dataclass(frozen=True)
class STADTubePrediction:
    video_id: str
    official_video_index: int
    slot_id: str
    actor_track_id: str
    class_id: int
    class_name: str
    score: float
    trajectory: tuple[FrameBox, ...]
    event_sha256: str
    adapter_config_sha256: str

    def __post_init__(self) -> None:
        if not all(
            (self.video_id, self.slot_id, self.actor_track_id, self.class_name)
        ):
            raise C16ContractError("prediction identity fields must be non-empty")
        if self.actor_track_id == NULL_ACTOR_ID:
            raise C16ContractError("a public STAD prediction cannot select the null actor")
        if self.official_video_index < 0 or self.class_id < 0:
            raise C16ContractError("video and class indices must be non-negative")
        _probability(self.score, "prediction.score")
        if not self.trajectory:
            raise C16ContractError("prediction trajectory must be non-empty")
        frame_indices = tuple(box.frame_index for box in self.trajectory)
        if frame_indices != tuple(sorted(set(frame_indices))):
            raise C16ContractError(
                "prediction trajectory frame indices must be unique and increasing"
            )
        for value, field in (
            (self.event_sha256, "event_sha256"),
            (self.adapter_config_sha256, "adapter_config_sha256"),
        ):
            if len(value) != 64 or any(char not in "0123456789abcdef" for char in value):
                raise C16ContractError(f"{field} must be a lowercase SHA-256")

    def to_mapping(self) -> dict[str, Any]:
        return {
            "video_id": self.video_id,
            "official_video_index": self.official_video_index,
            "slot_id": self.slot_id,
            "actor_track_id": self.actor_track_id,
            "class_id": self.class_id,
            "class_name": self.class_name,
            "score": self.score,
            "trajectory": [list(box.to_tube_row()) for box in self.trajectory],
            "event_sha256": self.event_sha256,
            "adapter_config_sha256": self.adapter_config_sha256,
        }


def _cosine_similarity(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right):
        raise C16ContractError("semantic and ontology embedding dimensions must match")
    dot = sum(float(a) * float(b) for a, b in zip(left, right))
    left_norm = math.sqrt(sum(float(value) ** 2 for value in left))
    right_norm = math.sqrt(sum(float(value) ** 2 for value in right))
    if left_norm == 0.0 or right_norm == 0.0:
        raise C16ContractError("semantic and ontology embeddings must have non-zero norm")
    return dot / (left_norm * right_norm)


def _semantic_distribution(
    slot: EventSlot,
    ontology: Sequence[OntologyEntry],
    temperature: float,
) -> tuple[float, ...]:
    logits = tuple(
        _cosine_similarity(slot.semantic_embedding, entry.embedding) / temperature
        for entry in ontology
    )
    maximum = max(logits)
    exponentials = tuple(math.exp(value - maximum) for value in logits)
    denominator = sum(exponentials)
    return tuple(value / denominator for value in exponentials)


def _slot_sha256(slot: EventSlot) -> str:
    payload = json.dumps(
        slot.to_mapping(), sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    return sha256(payload).hexdigest()


def _selected_actor(slot: EventSlot) -> str:
    ranked = sorted(
        slot.actor_track_distribution,
        key=lambda item: (-item[1], item[0]),
    )
    return ranked[0][0]


def _interpolate_box(
    points: Sequence[TubeControlPoint], time_seconds: float
) -> tuple[float, float, float, float]:
    if time_seconds <= points[0].time_seconds:
        point = points[0]
        return point.x1, point.y1, point.x2, point.y2
    if time_seconds >= points[-1].time_seconds:
        point = points[-1]
        return point.x1, point.y1, point.x2, point.y2
    for left, right in zip(points, points[1:]):
        if left.time_seconds <= time_seconds <= right.time_seconds:
            fraction = (time_seconds - left.time_seconds) / (
                right.time_seconds - left.time_seconds
            )
            return tuple(
                start + fraction * (end - start)
                for start, end in zip(
                    (left.x1, left.y1, left.x2, left.y2),
                    (right.x1, right.y1, right.x2, right.y2),
                )
            )  # type: ignore[return-value]
    raise C16ContractError("failed to interpolate tube control points")


def _trajectory(
    slot: EventSlot,
    video: VideoMetadata,
    coordinate_space: CoordinateSpace,
) -> tuple[FrameBox, ...]:
    if slot.interval is None:
        return ()
    start_zero_based = max(
        0, math.ceil(slot.interval.start_seconds * video.fps - 1e-9)
    )
    end_zero_based = min(
        video.frame_count - 1,
        math.floor(slot.interval.end_seconds * video.fps + 1e-9),
    )
    if end_zero_based < start_zero_based:
        raise C16ContractError("event interval contains no frame on the video timeline")

    boxes: list[FrameBox] = []
    for zero_based_index in range(start_zero_based, end_zero_based + 1):
        time_seconds = zero_based_index / video.fps
        x1, y1, x2, y2 = _interpolate_box(
            slot.tube_control_points, time_seconds
        )
        if coordinate_space is CoordinateSpace.PIXELS:
            x1, x2 = x1 * video.width, x2 * video.width
            y1, y2 = y1 * video.height, y2 * video.height
        boxes.append(
            FrameBox(
                frame_index=zero_based_index + video.frame_index_base,
                x1=x1,
                y1=y1,
                x2=x2,
                y2=y2,
            )
        )
    return tuple(boxes)


def _validate_ontology(ontology: Sequence[OntologyEntry]) -> tuple[OntologyEntry, ...]:
    if not ontology:
        raise C16ContractError("ontology must be non-empty")
    ordered = tuple(sorted(ontology, key=lambda entry: entry.class_id))
    class_ids = tuple(entry.class_id for entry in ordered)
    if class_ids != tuple(range(len(ordered))):
        raise C16ContractError("ontology class IDs must be contiguous and zero-based")
    if len({entry.name for entry in ordered}) != len(ordered):
        raise C16ContractError("ontology class names must be unique")
    dimensions = {len(entry.embedding) for entry in ordered}
    if len(dimensions) != 1:
        raise C16ContractError("ontology embeddings must share one dimension")
    return ordered


def adapt_event_set(
    event_set: EventSet,
    ontology: Sequence[OntologyEntry],
    video: VideoMetadata,
    config: AdapterConfig,
) -> tuple[STADTubePrediction, ...]:
    """Adapt a final event set without reading labels, counts or an LLM judge."""

    if event_set.video_id != video.video_id:
        raise C16ContractError("event-set and video metadata IDs must match")
    ordered_ontology = _validate_ontology(ontology)
    expected_dimension = len(ordered_ontology[0].embedding)
    adapter_sha = config.canonical_sha256()
    predictions: list[STADTubePrediction] = []

    for slot in sorted(event_set.slots, key=lambda item: item.slot_id):
        if len(slot.semantic_embedding) != expected_dimension:
            raise C16ContractError(
                f"slot {slot.slot_id!r} semantic embedding dimension does not match ontology"
            )
        actor_track_id = _selected_actor(slot)
        if actor_track_id == NULL_ACTOR_ID or slot.interval is None:
            continue
        status_probabilities = dict(slot.status_distribution)
        base_score = slot.p_exist * status_probabilities[ActionStatus.HAPPENED]
        semantic_probabilities = _semantic_distribution(
            slot, ordered_ontology, config.temperature
        )
        trajectory = _trajectory(slot, video, config.output_coordinate_space)
        event_sha = _slot_sha256(slot)

        for entry, semantic_probability in zip(
            ordered_ontology, semantic_probabilities
        ):
            score = base_score * semantic_probability
            if score <= 0.0 or score < config.score_threshold:
                continue
            predictions.append(
                STADTubePrediction(
                    video_id=event_set.video_id,
                    official_video_index=video.official_video_index,
                    slot_id=slot.slot_id,
                    actor_track_id=actor_track_id,
                    class_id=entry.class_id,
                    class_name=entry.name,
                    score=score,
                    trajectory=trajectory,
                    event_sha256=event_sha,
                    adapter_config_sha256=adapter_sha,
                )
            )

    return tuple(
        sorted(
            predictions,
            key=lambda item: (
                item.class_id,
                -item.score,
                item.video_id,
                item.slot_id,
                item.actor_track_id,
            ),
        )
    )


def to_official_frame_rows(
    predictions: Iterable[STADTubePrediction],
) -> tuple[tuple[float, ...], ...]:
    """Return rows shaped as [video_idx, frame, class, score, x1, y1, x2, y2]."""

    rows: list[tuple[float, ...]] = []
    for prediction in predictions:
        for box in prediction.trajectory:
            rows.append(
                (
                    prediction.official_video_index,
                    box.frame_index,
                    prediction.class_id,
                    prediction.score,
                    box.x1,
                    box.y1,
                    box.x2,
                    box.y2,
                )
            )
    return tuple(sorted(rows, key=lambda row: (row[2], -row[3], row[0], row[1])))


def to_official_video_records(
    predictions: Iterable[STADTubePrediction],
    *,
    class_count: int,
) -> tuple[tuple[tuple[str, float, tuple[tuple[float, ...], ...]], ...], ...]:
    """Return per-class records shaped as [video_id, score, tube(Nx5)]."""

    if class_count <= 0:
        raise C16ContractError("class_count must be positive")
    by_class: list[list[tuple[str, float, tuple[tuple[float, ...], ...]]]] = [
        [] for _ in range(class_count)
    ]
    for prediction in predictions:
        if prediction.class_id >= class_count:
            raise C16ContractError("prediction class_id exceeds class_count")
        tube = tuple(box.to_tube_row() for box in prediction.trajectory)
        by_class[prediction.class_id].append(
            (prediction.video_id, prediction.score, tube)
        )
    return tuple(
        tuple(sorted(records, key=lambda item: (-item[1], item[0], item[2])))
        for records in by_class
    )


def materialize_multisports_evaluator_payloads(
    predictions: Iterable[STADTubePrediction],
    *,
    class_count: int,
) -> tuple[Any, list[list[tuple[str, float, Any]]]]:
    """Materialize the exact NumPy container types consumed by the pinned evaluator.

    NumPy is imported lazily because the G5 contract layer itself remains a
    lightweight pure-Python package.  The caller owns pickle I/O and provenance.
    """

    try:
        import numpy as np
    except ImportError as exc:  # pragma: no cover - NumPy is in the evaluator env
        raise C16ContractError(
            "NumPy is required to materialize MultiSports evaluator payloads"
        ) from exc

    frozen_predictions = tuple(predictions)
    frame_rows = to_official_frame_rows(frozen_predictions)
    frame_payload = (
        np.asarray(frame_rows, dtype=np.float64)
        if frame_rows
        else np.empty((0, 8), dtype=np.float64)
    )
    if frame_payload.shape[1:] != (8,):
        raise C16ContractError("MultiSports frame payload must have shape [N, 8]")

    video_records = to_official_video_records(
        frozen_predictions, class_count=class_count
    )
    video_payload: list[list[tuple[str, float, Any]]] = []
    for records in video_records:
        materialized_class: list[tuple[str, float, Any]] = []
        for video_id, score, tube in records:
            tube_array = np.asarray(tube, dtype=np.float64)
            if tube_array.ndim != 2 or tube_array.shape[1] != 5:
                raise C16ContractError(
                    "MultiSports video tube payload must have shape [T, 5]"
                )
            materialized_class.append((video_id, score, tube_array))
        video_payload.append(materialized_class)
    return frame_payload, video_payload


def canonical_prediction_sha256(
    predictions: Iterable[STADTubePrediction],
) -> str:
    mappings = [
        prediction.to_mapping()
        for prediction in sorted(
            predictions,
            key=lambda item: (
                item.class_id,
                -item.score,
                item.video_id,
                item.slot_id,
                item.actor_track_id,
            ),
        )
    ]
    payload = json.dumps(
        mappings, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")
    return sha256(payload).hexdigest()
