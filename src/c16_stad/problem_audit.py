"""Train-only dataset diagnostics for the C16 problem-existence gate.

This module deliberately never exposes per-video rows.  It consumes the pinned
MultiSports train/validation annotation container, iterates ground truth only
for the training split, and emits aggregate dataset properties that are
forbidden from entering model training or threshold selection.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from hashlib import sha256
import io
import json
import math
from pathlib import Path
import pickle
from statistics import median, pstdev
from typing import Any, Iterable, Mapping, Sequence


PROBLEM_AUDIT_SCHEMA_VERSION = "c16.problem-existence-audit.v1"
MULTISPORTS_TRAINVAL_BYTES = 14_114_312
MULTISPORTS_TRAINVAL_SHA256 = (
    "e6579fb0986713c0a681dd0abef2475eedb416915706b69c3e8580f501a46942"
)
EXPECTED_SPORTS = (
    "aerobic_gymnastics",
    "basketball",
    "football",
    "volleyball",
)
EXPECTED_LABELS = 66
EXPECTED_TRAIN_VIDEOS = 1_574
EXPECTED_VALIDATION_VIDEOS = 555
EXPECTED_ANNOTATED_VIDEOS = 2_129


class C16ProblemAuditError(ValueError):
    """Raised when the diagnostic would cross its frozen data contract."""


class _RestrictedNumpyUnpickler(pickle.Unpickler):
    """Decode only NumPy arrays from an exact-hash annotation artifact."""

    _ALLOWED = {
        ("numpy", "dtype"),
        ("numpy", "ndarray"),
        ("numpy.core.multiarray", "_reconstruct"),
        ("numpy._core.multiarray", "_reconstruct"),
    }

    def find_class(self, module: str, name: str) -> Any:
        if (module, name) not in self._ALLOWED:
            raise pickle.UnpicklingError(f"blocked pickle global: {module}.{name}")
        return super().find_class(module, name)


def canonical_sha256(payload: Mapping[str, Any]) -> str:
    """Hash one JSON-compatible audit mapping deterministically."""

    encoded = json.dumps(
        payload, ensure_ascii=False, separators=(",", ":"), sort_keys=True
    ).encode("utf-8")
    return sha256(encoded).hexdigest()


def _sequence(value: Any, label: str) -> Sequence[Any]:
    if not isinstance(value, (list, tuple)):
        raise C16ProblemAuditError(f"{label} must be a list or tuple")
    return value


def _mapping(value: Any, label: str) -> Mapping[Any, Any]:
    if not isinstance(value, Mapping):
        raise C16ProblemAuditError(f"{label} must be a mapping")
    return value


def _partition(value: Any, label: str, expected: int) -> tuple[str, ...]:
    partitions = _sequence(value, label)
    if len(partitions) != 1:
        raise C16ProblemAuditError(f"{label} must contain exactly one partition")
    videos = _sequence(partitions[0], f"{label}[0]")
    if (
        len(videos) != expected
        or len(set(videos)) != expected
        or any(not isinstance(video, str) or "/" not in video for video in videos)
    ):
        raise C16ProblemAuditError(f"{label} identity/count contract failed")
    return tuple(videos)


def load_pinned_multisports_trainval(path: Path) -> tuple[Mapping[str, Any], str]:
    """Load the exact admitted train/validation container with a restricted pickle."""

    payload = path.read_bytes()
    digest = sha256(payload).hexdigest()
    if len(payload) != MULTISPORTS_TRAINVAL_BYTES or digest != MULTISPORTS_TRAINVAL_SHA256:
        raise C16ProblemAuditError("annotation bytes/SHA-256 do not match the pinned artifact")
    try:
        value = _RestrictedNumpyUnpickler(io.BytesIO(payload)).load()
    except (ImportError, ModuleNotFoundError, pickle.UnpicklingError) as exc:
        raise C16ProblemAuditError("pinned annotation failed restricted decoding") from exc
    return _mapping(value, "annotation root"), digest


def _entropy_bits(counts: Iterable[int]) -> float:
    values = [int(value) for value in counts if int(value) > 0]
    total = sum(values)
    if total == 0:
        return 0.0
    return -sum((value / total) * math.log2(value / total) for value in values)


def _mean(values: Sequence[float | int]) -> float:
    return float(sum(values) / len(values)) if values else 0.0


def _median_absolute_error(values: Sequence[int]) -> tuple[float, float]:
    if not values:
        return 0.0, 0.0
    center = float(median(values))
    return center, _mean([abs(value - center) for value in values])


def _pairwise_jaccard_distance(values: Sequence[frozenset[int]]) -> float:
    numerator = 0.0
    denominator = 0
    for left_index, left in enumerate(values):
        for right in values[left_index + 1 :]:
            union = left | right
            similarity = 1.0 if not union else len(left & right) / len(union)
            numerator += 1.0 - similarity
            denominator += 1
    return numerator / denominator if denominator else 0.0


def _different_pair_fraction(signatures: Counter[tuple[int, ...]]) -> float:
    total = sum(signatures.values())
    pairs = total * (total - 1) // 2
    if pairs == 0:
        return 0.0
    same = sum(count * (count - 1) // 2 for count in signatures.values())
    return (pairs - same) / pairs


def summarize_training_annotations(annotation: Mapping[str, Any]) -> Mapping[str, Any]:
    """Return aggregate train-only evidence for theme-conditioned underdetermination.

    Validation video IDs are read only to enforce split disjointness.  Validation
    ``gttubes`` values are never indexed or iterated.
    """

    expected_keys = {
        "gttubes",
        "labels",
        "nframes",
        "resolution",
        "test_videos",
        "train_videos",
    }
    if set(annotation) != expected_keys:
        raise C16ProblemAuditError("annotation top-level schema is not pinned")

    labels = _sequence(annotation["labels"], "labels")
    if len(labels) != EXPECTED_LABELS or any(not isinstance(value, str) for value in labels):
        raise C16ProblemAuditError("label ontology contract failed")
    train_videos = _partition(
        annotation["train_videos"], "train_videos", EXPECTED_TRAIN_VIDEOS
    )
    validation_videos = _partition(
        annotation["test_videos"], "test_videos", EXPECTED_VALIDATION_VIDEOS
    )
    train_set = set(train_videos)
    validation_set = set(validation_videos)
    if train_set & validation_set:
        raise C16ProblemAuditError("train/validation identities overlap")

    gttubes = _mapping(annotation["gttubes"], "gttubes")
    nframes = _mapping(annotation["nframes"], "nframes")
    resolutions = _mapping(annotation["resolution"], "resolution")
    all_ids = train_set | validation_set
    if (
        len(all_ids) != EXPECTED_ANNOTATED_VIDEOS
        or set(gttubes) != all_ids
        or set(nframes) != all_ids
        or set(resolutions) != all_ids
    ):
        raise C16ProblemAuditError("split metadata/annotation coverage contract failed")

    try:
        import numpy as np
    except ImportError as exc:
        raise C16ProblemAuditError("NumPy is required for the isolated audit") from exc

    records_by_theme: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    total_tubes = 0
    total_box_rows = 0
    for video_id in train_videos:
        theme = video_id.split("/", 1)[0]
        if theme not in EXPECTED_SPORTS:
            raise C16ProblemAuditError(f"unexpected coarse theme: {theme}")
        frame_count = nframes[video_id]
        if not isinstance(frame_count, int) or isinstance(frame_count, bool) or frame_count <= 0:
            raise C16ProblemAuditError(f"invalid frame count for {video_id}")
        resolution = _sequence(resolutions[video_id], f"resolution[{video_id}]")
        if len(resolution) != 2 or any(
            not isinstance(value, int) or isinstance(value, bool) or value <= 0
            for value in resolution
        ):
            raise C16ProblemAuditError(f"invalid resolution for {video_id}")

        per_class = _mapping(gttubes[video_id], f"gttubes[{video_id}]")
        action_set: set[int] = set()
        intervals: list[tuple[int, int, int]] = []
        normalized_durations: list[float] = []
        tube_count = 0
        box_rows = 0
        for raw_class_id, raw_tubes in per_class.items():
            if not isinstance(raw_class_id, (int, np.integer)):
                raise C16ProblemAuditError(f"non-integer action class for {video_id}")
            class_id = int(raw_class_id)
            if class_id < 0 or class_id >= len(labels):
                raise C16ProblemAuditError(f"action class is out of range for {video_id}")
            tubes = _sequence(raw_tubes, f"gttubes[{video_id}][{class_id}]")
            if not tubes:
                raise C16ProblemAuditError(f"empty action tube list for {video_id}")
            action_set.add(class_id)
            for raw_tube in tubes:
                tube = np.asarray(raw_tube)
                if tube.ndim != 2 or tube.shape[0] <= 0 or tube.shape[1] != 5:
                    raise C16ProblemAuditError(f"invalid tube shape for {video_id}")
                if not np.isfinite(tube).all():
                    raise C16ProblemAuditError(f"non-finite tube for {video_id}")
                frames = tube[:, 0]
                rounded = np.rint(frames).astype(np.int64)
                if not np.array_equal(frames, rounded):
                    raise C16ProblemAuditError(f"non-integer tube frames for {video_id}")
                if rounded[0] < 1 or rounded[-1] > frame_count:
                    raise C16ProblemAuditError(f"tube frame is out of bounds for {video_id}")
                if not np.array_equal(rounded, np.arange(rounded[0], rounded[-1] + 1)):
                    raise C16ProblemAuditError(f"non-contiguous tube for {video_id}")
                start, end = int(rounded[0]), int(rounded[-1])
                intervals.append((class_id, start, end))
                normalized_durations.append((end - start + 1) / frame_count)
                tube_count += 1
                box_rows += int(tube.shape[0])

        if not action_set or tube_count <= 0:
            raise C16ProblemAuditError(f"training video has no annotated event: {video_id}")

        tube_active = np.zeros(frame_count + 2, dtype=np.int32)
        class_active = np.zeros((len(action_set), frame_count + 1), dtype=np.bool_)
        class_to_row = {class_id: index for index, class_id in enumerate(sorted(action_set))}
        for class_id, start, end in intervals:
            tube_active[start] += 1
            tube_active[end + 1] -= 1
            class_active[class_to_row[class_id], start : end + 1] = True
        tube_concurrency = np.cumsum(tube_active)[1 : frame_count + 1]
        action_concurrency = class_active[:, 1 : frame_count + 1].sum(axis=0)
        interval_signature = tuple(
            sorted(
                (
                    class_id,
                    round(start / frame_count, 6),
                    round(end / frame_count, 6),
                )
                for class_id, start, end in intervals
            )
        )
        records_by_theme[theme].append(
            {
                "action_set": frozenset(action_set),
                "action_signature": tuple(sorted(action_set)),
                "interval_signature": interval_signature,
                "class_count": len(action_set),
                "tube_count": tube_count,
                "box_rows": box_rows,
                "normalized_durations": tuple(normalized_durations),
                "max_simultaneous_tubes": int(tube_concurrency.max(initial=0)),
                "max_simultaneous_actions": int(action_concurrency.max(initial=0)),
                "multiple_tube_frame_fraction": float((tube_concurrency >= 2).mean()),
                "multiple_action_frame_fraction": float((action_concurrency >= 2).mean()),
            }
        )
        total_tubes += tube_count
        total_box_rows += box_rows

    if tuple(sorted(records_by_theme)) != tuple(sorted(EXPECTED_SPORTS)):
        raise C16ProblemAuditError("not all frozen coarse themes are represented")

    themes: dict[str, Mapping[str, Any]] = {}
    modal_correct = 0
    weighted_entropy = 0.0
    all_duration_values: list[float] = []
    all_class_counts: list[int] = []
    all_tube_counts: list[int] = []
    for theme in EXPECTED_SPORTS:
        records = records_by_theme[theme]
        action_signatures = Counter(record["action_signature"] for record in records)
        interval_signatures = Counter(record["interval_signature"] for record in records)
        class_counts = [int(record["class_count"]) for record in records]
        tube_counts = [int(record["tube_count"]) for record in records]
        durations = [
            float(value)
            for record in records
            for value in record["normalized_durations"]
        ]
        modal = max(action_signatures.values())
        modal_correct += modal
        entropy = _entropy_bits(action_signatures.values())
        weighted_entropy += len(records) * entropy
        class_center, class_mae = _median_absolute_error(class_counts)
        tube_center, tube_mae = _median_absolute_error(tube_counts)
        themes[theme] = {
            "videos": len(records),
            "unique_action_sets": len(action_signatures),
            "action_set_entropy_bits": entropy,
            "theme_only_exact_action_set_accuracy_ceiling": modal / len(records),
            "different_action_set_pair_fraction": _different_pair_fraction(action_signatures),
            "mean_pairwise_action_set_jaccard_distance": _pairwise_jaccard_distance(
                [record["action_set"] for record in records]
            ),
            "action_class_count": {
                "min": min(class_counts),
                "median": float(median(class_counts)),
                "mean": _mean(class_counts),
                "max": max(class_counts),
                "theme_only_median_prediction": class_center,
                "theme_only_mean_absolute_error": class_mae,
            },
            "tube_instance_count": {
                "min": min(tube_counts),
                "median": float(median(tube_counts)),
                "mean": _mean(tube_counts),
                "max": max(tube_counts),
                "theme_only_median_prediction": tube_center,
                "theme_only_mean_absolute_error": tube_mae,
            },
            "unique_normalized_interval_sets": len(interval_signatures),
            "normalized_tube_duration_std": float(pstdev(durations)) if durations else 0.0,
            "videos_with_multiple_action_classes_fraction": _mean(
                [count >= 2 for count in class_counts]
            ),
            "videos_with_multiple_tubes_fraction": _mean([count >= 2 for count in tube_counts]),
            "mean_max_simultaneous_tubes": _mean(
                [record["max_simultaneous_tubes"] for record in records]
            ),
            "mean_max_simultaneous_actions": _mean(
                [record["max_simultaneous_actions"] for record in records]
            ),
            "mean_multiple_tube_frame_fraction": _mean(
                [record["multiple_tube_frame_fraction"] for record in records]
            ),
            "mean_multiple_action_frame_fraction": _mean(
                [record["multiple_action_frame_fraction"] for record in records]
            ),
        }
        all_duration_values.extend(durations)
        all_class_counts.extend(class_counts)
        all_tube_counts.extend(tube_counts)

    gates = {
        "every_theme_has_multiple_action_sets": all(
            themes[theme]["unique_action_sets"] > 1 for theme in EXPECTED_SPORTS
        ),
        "every_theme_has_action_cardinality_variation": all(
            themes[theme]["action_class_count"]["min"]
            < themes[theme]["action_class_count"]["max"]
            for theme in EXPECTED_SPORTS
        ),
        "every_theme_has_tube_count_variation": all(
            themes[theme]["tube_instance_count"]["min"]
            < themes[theme]["tube_instance_count"]["max"]
            for theme in EXPECTED_SPORTS
        ),
        "every_theme_has_temporal_variation": all(
            themes[theme]["unique_normalized_interval_sets"] > 1
            and themes[theme]["normalized_tube_duration_std"] > 0.0
            for theme in EXPECTED_SPORTS
        ),
    }
    status = "PASS_THEME_ONLY_UNDERDETERMINATION" if all(gates.values()) else "FAIL"
    return {
        "schema_version": PROBLEM_AUDIT_SCHEMA_VERSION,
        "evidence_level": "dataset_property_diagnostic",
        "status": status,
        "policy": {
            "ground_truth_values_iterated_split": "train-only",
            "validation_ids_read_for_disjointness_only": True,
            "validation_ground_truth_values_iterated": False,
            "heldout_test_artifact_accessed": False,
            "parse_anno_executed": False,
            "model_loaded": False,
            "target_labels_entered_model_or_loss": False,
            "artifact_forbidden_for_training": True,
            "artifact_forbidden_for_threshold_selection": True,
            "eligible_for_paper_performance_table": False,
        },
        "train_summary": {
            "videos": len(train_videos),
            "coarse_themes": len(records_by_theme),
            "ontology_classes_not_used_as_model_input": len(labels),
            "ground_truth_tube_instances": total_tubes,
            "ground_truth_box_rows": total_box_rows,
            "conditional_action_set_entropy_bits_given_theme": weighted_entropy
            / len(train_videos),
            "theme_only_exact_action_set_accuracy_ceiling": modal_correct
            / len(train_videos),
            "normalized_tube_duration_std": float(pstdev(all_duration_values)),
            "action_class_count_mean": _mean(all_class_counts),
            "tube_instance_count_mean": _mean(all_tube_counts),
        },
        "themes": themes,
        "gates": gates,
        "admissible_claim": (
            "Within every coarse sport theme, the annotated per-video action set, "
            "event count and temporal realization vary; theme alone cannot determine "
            "the required STAD output."
        ),
        "non_admissible_claims": [
            "C16-A is learnable or better than a baseline",
            "Qwen3-VL is necessary",
            "attempted, incomplete or absent actions are annotated by MultiSports",
            "tube instances are persistent actor identities",
            "wrong-actor false positives are reduced",
            "any official validation or held-out-test performance improved",
        ],
    }


def audit_pinned_multisports_train(path: Path) -> Mapping[str, Any]:
    """Run the frozen problem audit and bind it to the exact source artifact."""

    annotation, digest = load_pinned_multisports_trainval(path)
    result = dict(summarize_training_annotations(annotation))
    result["source"] = {
        "artifact": path.as_posix(),
        "bytes": MULTISPORTS_TRAINVAL_BYTES,
        "sha256": digest,
        "container_contains": "train+official-validation",
        "iterated_ground_truth_split": "train-only",
    }
    return result
