"""CPU-only contracts for C16 event-set predictions.

This module deliberately contains no model or dataset code.  It defines the
label-free object crossing the Video-LLM/output-adapter boundary and rejects
ambiguous or malformed geometry before any efficacy run is possible.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from hashlib import sha256
import json
import math
import re
from typing import Any, Mapping, Sequence


EVENT_SCHEMA_VERSION = "c16-event-set-v0.1"
NULL_ACTOR_ID = "__null_actor__"
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_PROBABILITY_TOLERANCE = 1e-6
_TIME_TOLERANCE = 1e-9


class C16ContractError(ValueError):
    """Raised when a C16 event or adapter input violates the frozen contract."""


class ActionStatus(str, Enum):
    HAPPENED = "happened"
    ATTEMPTED = "attempted"
    INCOMPLETE = "incomplete"
    ABSENT = "absent"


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


def _sha256(value: str, field: str) -> str:
    value = str(value).lower()
    if not _SHA256_RE.fullmatch(value):
        raise C16ContractError(f"{field} must be a 64-character SHA-256")
    return value


def _require_mapping(value: Any, field: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise C16ContractError(f"{field} must be an object")
    return value


def _validate_distribution(
    items: Sequence[tuple[Any, float]],
    field: str,
    *,
    expected_keys: set[Any] | None = None,
) -> None:
    if not items:
        raise C16ContractError(f"{field} must be non-empty")
    keys: set[Any] = set()
    total = 0.0
    for key, probability in items:
        if key in keys:
            raise C16ContractError(f"{field} contains duplicate key {key!r}")
        keys.add(key)
        total += _probability(probability, f"{field}[{key!r}]")
    if expected_keys is not None and keys != expected_keys:
        raise C16ContractError(
            f"{field} keys must be exactly {sorted(str(key) for key in expected_keys)}"
        )
    if abs(total - 1.0) > _PROBABILITY_TOLERANCE:
        raise C16ContractError(f"{field} probabilities must sum to 1, got {total}")


@dataclass(frozen=True)
class TimeInterval:
    """A closed interval in absolute video seconds."""

    start_seconds: float
    end_seconds: float

    def __post_init__(self) -> None:
        start = _finite(self.start_seconds, "interval.start_seconds")
        end = _finite(self.end_seconds, "interval.end_seconds")
        if start < 0.0 or end < start:
            raise C16ContractError(
                "interval must satisfy 0 <= start_seconds <= end_seconds"
            )

    def to_mapping(self) -> dict[str, float]:
        return {
            "start_seconds": self.start_seconds,
            "end_seconds": self.end_seconds,
        }

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "TimeInterval":
        data = _require_mapping(value, "interval")
        try:
            return cls(
                start_seconds=float(data["start_seconds"]),
                end_seconds=float(data["end_seconds"]),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise C16ContractError("invalid interval mapping") from exc


@dataclass(frozen=True)
class TubeControlPoint:
    """One normalized xyxy box at an absolute video time."""

    time_seconds: float
    x1: float
    y1: float
    x2: float
    y2: float

    def __post_init__(self) -> None:
        time = _finite(self.time_seconds, "control_point.time_seconds")
        if time < 0.0:
            raise C16ContractError("control_point.time_seconds must be non-negative")
        coordinates = (
            _finite(self.x1, "control_point.x1"),
            _finite(self.y1, "control_point.y1"),
            _finite(self.x2, "control_point.x2"),
            _finite(self.y2, "control_point.y2"),
        )
        if any(value < 0.0 or value > 1.0 for value in coordinates):
            raise C16ContractError("control-point coordinates must be normalized to [0, 1]")
        if coordinates[2] <= coordinates[0] or coordinates[3] <= coordinates[1]:
            raise C16ContractError("control point must satisfy x2 > x1 and y2 > y1")

    def to_mapping(self) -> dict[str, float]:
        return {
            "time_seconds": self.time_seconds,
            "x1": self.x1,
            "y1": self.y1,
            "x2": self.x2,
            "y2": self.y2,
        }

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "TubeControlPoint":
        data = _require_mapping(value, "control_point")
        try:
            return cls(
                time_seconds=float(data["time_seconds"]),
                x1=float(data["x1"]),
                y1=float(data["y1"]),
                x2=float(data["x2"]),
                y2=float(data["y2"]),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise C16ContractError("invalid control-point mapping") from exc


@dataclass(frozen=True)
class EventSlot:
    """One null-aware actor-centric event emitted by the C16 model boundary."""

    slot_id: str
    p_exist: float
    p_null: float
    actor_track_distribution: tuple[tuple[str, float], ...]
    interval: TimeInterval | None
    tube_control_points: tuple[TubeControlPoint, ...]
    semantic_embedding: tuple[float, ...]
    status_distribution: tuple[tuple[ActionStatus, float], ...]
    confidence: float
    evidence_pointers: tuple[str, ...] = ()
    optional_open_description: str | None = None

    def __post_init__(self) -> None:
        if not self.slot_id:
            raise C16ContractError("slot_id must be non-empty")
        p_exist = _probability(self.p_exist, "p_exist")
        p_null = _probability(self.p_null, "p_null")
        if abs(p_exist + p_null - 1.0) > _PROBABILITY_TOLERANCE:
            raise C16ContractError("p_exist and p_null must sum to 1")

        _validate_distribution(
            self.actor_track_distribution, "actor_track_distribution"
        )
        actor_ids = {actor_id for actor_id, _ in self.actor_track_distribution}
        if any(not isinstance(actor_id, str) or not actor_id for actor_id in actor_ids):
            raise C16ContractError("actor IDs must be non-empty strings")
        if NULL_ACTOR_ID not in actor_ids:
            raise C16ContractError(
                f"actor_track_distribution must contain {NULL_ACTOR_ID!r}"
            )

        expected_statuses = set(ActionStatus)
        if any(not isinstance(status, ActionStatus) for status, _ in self.status_distribution):
            raise C16ContractError("status_distribution keys must be ActionStatus values")
        _validate_distribution(
            self.status_distribution,
            "status_distribution",
            expected_keys=expected_statuses,
        )

        if not self.semantic_embedding:
            raise C16ContractError("semantic_embedding must be non-empty")
        for index, value in enumerate(self.semantic_embedding):
            _finite(value, f"semantic_embedding[{index}]")
        _probability(self.confidence, "confidence")

        if len(set(self.evidence_pointers)) != len(self.evidence_pointers):
            raise C16ContractError("evidence_pointers must be unique")
        if any(not pointer for pointer in self.evidence_pointers):
            raise C16ContractError("evidence_pointers must be non-empty strings")
        if self.optional_open_description is not None and not self.optional_open_description.strip():
            raise C16ContractError("optional_open_description cannot be blank")

        actor_probabilities = dict(self.actor_track_distribution)
        status_probabilities = dict(self.status_distribution)
        if self.interval is None:
            if self.tube_control_points:
                raise C16ContractError("a null event cannot contain tube control points")
            if p_null < 1.0 - _PROBABILITY_TOLERANCE:
                raise C16ContractError("an event without an interval must be fully null")
            if actor_probabilities[NULL_ACTOR_ID] < 1.0 - _PROBABILITY_TOLERANCE:
                raise C16ContractError("a null event must select the null actor")
            if status_probabilities[ActionStatus.ABSENT] < 1.0 - _PROBABILITY_TOLERANCE:
                raise C16ContractError("a null event must have absent status")
            return

        if not self.tube_control_points:
            raise C16ContractError("a non-null event must contain tube control points")
        times = tuple(point.time_seconds for point in self.tube_control_points)
        if times != tuple(sorted(set(times))):
            raise C16ContractError(
                "tube control-point times must be unique and strictly increasing"
            )
        if abs(times[0] - self.interval.start_seconds) > _TIME_TOLERANCE:
            raise C16ContractError("first control point must equal interval start")
        if abs(times[-1] - self.interval.end_seconds) > _TIME_TOLERANCE:
            raise C16ContractError("last control point must equal interval end")
        if self.interval.end_seconds > self.interval.start_seconds and len(times) < 2:
            raise C16ContractError("a positive-duration event needs at least two control points")

    def to_mapping(self) -> dict[str, Any]:
        return {
            "slot_id": self.slot_id,
            "p_exist": self.p_exist,
            "p_null": self.p_null,
            "actor_track_distribution": {
                actor_id: probability
                for actor_id, probability in sorted(self.actor_track_distribution)
            },
            "interval": None if self.interval is None else self.interval.to_mapping(),
            "tube_control_points": [
                point.to_mapping() for point in self.tube_control_points
            ],
            "semantic_embedding": list(self.semantic_embedding),
            "status_distribution": {
                status.value: probability
                for status, probability in sorted(
                    self.status_distribution, key=lambda item: item[0].value
                )
            },
            "confidence": self.confidence,
            "evidence_pointers": list(self.evidence_pointers),
            "optional_open_description": self.optional_open_description,
        }

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "EventSlot":
        data = _require_mapping(value, "event_slot")
        try:
            actor_distribution = _require_mapping(
                data["actor_track_distribution"], "actor_track_distribution"
            )
            status_distribution = _require_mapping(
                data["status_distribution"], "status_distribution"
            )
            raw_interval = data["interval"]
            return cls(
                slot_id=str(data["slot_id"]),
                p_exist=float(data["p_exist"]),
                p_null=float(data["p_null"]),
                actor_track_distribution=tuple(
                    (str(actor_id), float(probability))
                    for actor_id, probability in actor_distribution.items()
                ),
                interval=(
                    None
                    if raw_interval is None
                    else TimeInterval.from_mapping(_require_mapping(raw_interval, "interval"))
                ),
                tube_control_points=tuple(
                    TubeControlPoint.from_mapping(
                        _require_mapping(point, "tube_control_points[]")
                    )
                    for point in data["tube_control_points"]
                ),
                semantic_embedding=tuple(float(item) for item in data["semantic_embedding"]),
                status_distribution=tuple(
                    (ActionStatus(str(status)), float(probability))
                    for status, probability in status_distribution.items()
                ),
                confidence=float(data["confidence"]),
                evidence_pointers=tuple(str(item) for item in data.get("evidence_pointers", ())),
                optional_open_description=(
                    None
                    if data.get("optional_open_description") is None
                    else str(data["optional_open_description"])
                ),
            )
        except C16ContractError:
            raise
        except (KeyError, TypeError, ValueError) as exc:
            raise C16ContractError("invalid event-slot mapping") from exc


@dataclass(frozen=True)
class EventSet:
    """A final, memory-merged set of event slots for one video."""

    video_id: str
    coarse_theme: str
    slots: tuple[EventSlot, ...]
    source_window_ids: tuple[str, ...]
    model_revision: str
    track_artifact_sha256: str
    config_sha256: str
    schema_version: str = EVENT_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != EVENT_SCHEMA_VERSION:
            raise C16ContractError(
                f"schema_version must equal {EVENT_SCHEMA_VERSION!r}"
            )
        if not self.video_id or not self.coarse_theme.strip():
            raise C16ContractError("video_id and coarse_theme must be non-empty")
        if not self.slots:
            raise C16ContractError("event set must contain at least one slot")
        slot_ids = tuple(slot.slot_id for slot in self.slots)
        if len(set(slot_ids)) != len(slot_ids):
            raise C16ContractError("event slot IDs must be unique")
        if not self.source_window_ids or any(not item for item in self.source_window_ids):
            raise C16ContractError("source_window_ids must contain non-empty IDs")
        if len(set(self.source_window_ids)) != len(self.source_window_ids):
            raise C16ContractError("source_window_ids must be unique")
        if not self.model_revision:
            raise C16ContractError("model_revision must be non-empty")
        _sha256(self.track_artifact_sha256, "track_artifact_sha256")
        _sha256(self.config_sha256, "config_sha256")

    def to_mapping(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "video_id": self.video_id,
            "coarse_theme": self.coarse_theme,
            "slots": [
                slot.to_mapping() for slot in sorted(self.slots, key=lambda item: item.slot_id)
            ],
            "source_window_ids": sorted(self.source_window_ids),
            "model_revision": self.model_revision,
            "track_artifact_sha256": self.track_artifact_sha256,
            "config_sha256": self.config_sha256,
        }

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "EventSet":
        data = _require_mapping(value, "event_set")
        try:
            return cls(
                schema_version=str(data["schema_version"]),
                video_id=str(data["video_id"]),
                coarse_theme=str(data["coarse_theme"]),
                slots=tuple(
                    EventSlot.from_mapping(_require_mapping(slot, "slots[]"))
                    for slot in data["slots"]
                ),
                source_window_ids=tuple(str(item) for item in data["source_window_ids"]),
                model_revision=str(data["model_revision"]),
                track_artifact_sha256=str(data["track_artifact_sha256"]),
                config_sha256=str(data["config_sha256"]),
            )
        except C16ContractError:
            raise
        except (KeyError, TypeError, ValueError) as exc:
            raise C16ContractError("invalid event-set mapping") from exc

    def canonical_sha256(self) -> str:
        payload = json.dumps(
            self.to_mapping(), sort_keys=True, separators=(",", ":"), ensure_ascii=False
        ).encode("utf-8")
        return sha256(payload).hexdigest()


def event_token_strings(count: int) -> tuple[str, ...]:
    """Return the frozen learned-event token names without touching a tokenizer."""

    if not isinstance(count, int) or isinstance(count, bool) or count <= 0 or count > 1000:
        raise C16ContractError("event token count must be an integer in [1, 1000]")
    width = max(2, len(str(count - 1)))
    return tuple(f"<|event_{index:0{width}d}|>" for index in range(count))
