"""Real-MultiSports media admission and processor-native Qwen batching."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import platform
import tempfile
from typing import Any, Mapping, Sequence

from .firewall import assert_label_free_training_metadata
from .real_video_manifest import (
    canonical_real_video_sha256,
    select_real_video_preflight_records,
    training_metadata_from_core_record,
    verify_real_video_split_manifest,
)


REAL_VIDEO_MEDIA_RECEIPT_SCHEMA_VERSION = "c16.real-video-media-receipt.v1"
REAL_VIDEO_PREFLIGHT_EVIDENCE_SCHEMA_VERSION = "c16.real-video-preflight-evidence.v1"


class C16RealVideoPreflightError(ValueError):
    """Raised when real-media or native-batching evidence fails closed."""


def _sha256_file(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def uniform_sample_indices(frame_count: int, sample_count: int) -> tuple[int, ...]:
    """Return deterministic endpoint-inclusive frame indices without duplicates."""

    if (
        not isinstance(frame_count, int)
        or isinstance(frame_count, bool)
        or frame_count <= 0
        or not isinstance(sample_count, int)
        or isinstance(sample_count, bool)
        or sample_count <= 0
        or sample_count > frame_count
    ):
        raise C16RealVideoPreflightError("sample_count must be within the real frame count")
    if sample_count == 1:
        return (0,)
    indices = tuple(
        (index * (frame_count - 1)) // (sample_count - 1)
        for index in range(sample_count)
    )
    if len(set(indices)) != sample_count or indices[0] != 0 or indices[-1] != frame_count - 1:
        raise C16RealVideoPreflightError("uniform sampling did not produce unique endpoints")
    return indices


def _timestamps(reader: Any, indices: Sequence[int], fps: float) -> tuple[float, ...]:
    try:
        raw = reader.get_frame_timestamp(list(indices))
        if hasattr(raw, "asnumpy"):
            raw = raw.asnumpy()
        values = raw.tolist() if hasattr(raw, "tolist") else raw
        timestamps = tuple(
            float(value[0] if isinstance(value, (list, tuple)) else value)
            for value in values
        )
    except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
        raise C16RealVideoPreflightError(
            "decoder did not expose exact sampled-frame timestamps"
        ) from exc
    if len(timestamps) != len(indices) or any(
        not math.isfinite(value) or value < 0.0 for value in timestamps
    ):
        raise C16RealVideoPreflightError("sample timestamps are malformed")
    if any(right < left for left, right in zip(timestamps, timestamps[1:])):
        raise C16RealVideoPreflightError("sample timestamps are not monotonic")
    tolerance = max(0.05, 2.0 / fps)
    if any(abs(timestamp - index / fps) > tolerance for timestamp, index in zip(timestamps, indices)):
        raise C16RealVideoPreflightError("decoder timestamps disagree with frame/FPS indexing")
    return timestamps


@dataclass(frozen=True)
class DecodedRealVideo:
    video_id: str
    coarse_theme: str
    media_path: Path
    media_bytes: int
    media_sha256: str
    frame_count: int
    fps: float
    width: int
    height: int
    sample_indices: tuple[int, ...]
    sample_timestamps_seconds: tuple[float, ...]
    sampled_rgb_sha256: str
    frames: tuple[Any, ...]

    def receipt_record(self, media_root: Path) -> Mapping[str, Any]:
        return {
            "video_id": self.video_id,
            "coarse_theme": self.coarse_theme,
            "relative_path": self.media_path.relative_to(media_root).as_posix(),
            "bytes": self.media_bytes,
            "sha256": self.media_sha256,
            "frame_count": self.frame_count,
            "fps": self.fps,
            "resolution_hw": [self.height, self.width],
            "sample_indices": list(self.sample_indices),
            "sample_timestamps_seconds": list(self.sample_timestamps_seconds),
            "sampled_rgb_sha256": self.sampled_rgb_sha256,
        }


def decode_real_video(
    path: Path,
    *,
    video_id: str,
    coarse_theme: str,
    sample_count: int,
) -> DecodedRealVideo:
    """Decode sparse frames from one real MP4 and bind pixels to the file hash."""

    try:
        import decord
        from PIL import Image
    except ImportError as exc:
        raise C16RealVideoPreflightError("decord and Pillow are required") from exc

    path = path.resolve()
    if not path.is_file() or path.is_symlink():
        raise C16RealVideoPreflightError(f"real media is absent or a symlink: {path}")
    try:
        reader = decord.VideoReader(str(path), ctx=decord.cpu(0), num_threads=2)
    except Exception as exc:
        raise C16RealVideoPreflightError(f"real MP4 decode failed: {video_id}") from exc
    frame_count = len(reader)
    fps = float(reader.get_avg_fps())
    if frame_count <= 0 or not math.isfinite(fps) or fps <= 0.0:
        raise C16RealVideoPreflightError(f"invalid frame count/FPS: {video_id}")
    indices = uniform_sample_indices(frame_count, sample_count)
    timestamps = _timestamps(reader, indices, fps)
    try:
        raw = reader.get_batch(list(indices))
        if hasattr(raw, "asnumpy"):
            raw = raw.asnumpy()
    except Exception as exc:
        raise C16RealVideoPreflightError(f"sampled decode failed: {video_id}") from exc
    if getattr(raw, "ndim", None) != 4 or raw.shape[0] != sample_count or raw.shape[-1] != 3:
        raise C16RealVideoPreflightError(f"decoded RGB tensor shape is invalid: {video_id}")
    if str(raw.dtype) != "uint8":
        raise C16RealVideoPreflightError(f"decoded RGB tensor must be uint8: {video_id}")
    height, width = int(raw.shape[1]), int(raw.shape[2])
    if height <= 0 or width <= 0:
        raise C16RealVideoPreflightError(f"decoded resolution is invalid: {video_id}")
    frames = tuple(Image.fromarray(frame, mode="RGB") for frame in raw)
    return DecodedRealVideo(
        video_id=video_id,
        coarse_theme=coarse_theme,
        media_path=path,
        media_bytes=path.stat().st_size,
        media_sha256=_sha256_file(path),
        frame_count=frame_count,
        fps=fps,
        width=width,
        height=height,
        sample_indices=indices,
        sample_timestamps_seconds=timestamps,
        sampled_rgb_sha256=sha256(raw.tobytes(order="C")).hexdigest(),
        frames=frames,
    )


def build_real_video_media_receipt(
    split_manifest: Mapping[str, Any],
    *,
    split_manifest_path: Path,
    media_root: Path,
    sample_count: int,
) -> Mapping[str, Any]:
    """Admit exactly the two frozen train-core real videos for structural preflight."""

    verify_real_video_split_manifest(split_manifest)
    media_root = media_root.resolve()
    selected = select_real_video_preflight_records(split_manifest)
    decoded: list[DecodedRealVideo] = []
    for record in selected:
        model_metadata = training_metadata_from_core_record(record)
        assert_label_free_training_metadata(model_metadata)
        decoded.append(
            decode_real_video(
                media_root / record["media_member"],
                video_id=record["video_id"],
                coarse_theme=record["coarse_theme"],
                sample_count=sample_count,
            )
        )
    base: dict[str, Any] = {
        "schema_version": REAL_VIDEO_MEDIA_RECEIPT_SCHEMA_VERSION,
        "status": "PASS_REAL_MEDIA_ADMISSION",
        "artifact_class": "infrastructure_evidence",
        "claim_admission": "NO_STAD_EFFICACY_CLAIM",
        "source": {
            "split_manifest_path": split_manifest_path.as_posix(),
            "split_manifest_file_sha256": _sha256_file(split_manifest_path),
            "split_manifest_sha256": split_manifest["manifest_sha256"],
            "selection_rule": "lowest-hash train-core video from each of first two lexicographic sports",
        },
        "decode": {
            "implementation": "decord.VideoReader",
            "sample_count_per_video": sample_count,
            "sample_rule": "endpoint-inclusive integer uniform indices",
            "timestamp_source": "decord.get_frame_timestamp",
        },
        "records": [video.receipt_record(media_root) for video in decoded],
        "policy": {
            "real_multisports_media_only": True,
            "synthetic_video_used": False,
            "fine_action_labels_read": False,
            "ground_truth_tubes_read": False,
            "validation_or_heldout_media_read": False,
            "eligible_for_paper_performance_table": False,
        },
        "runtime": {"hostname": platform.node(), "python_pid": os.getpid()},
    }
    base["receipt_sha256"] = canonical_real_video_sha256(base)
    validate_real_video_media_receipt(base, split_manifest)
    return base


def validate_real_video_media_receipt(
    receipt: Mapping[str, Any], split_manifest: Mapping[str, Any]
) -> None:
    verify_real_video_split_manifest(split_manifest)
    if receipt.get("schema_version") != REAL_VIDEO_MEDIA_RECEIPT_SCHEMA_VERSION:
        raise C16RealVideoPreflightError("unexpected real-media receipt schema")
    if (
        receipt.get("status") != "PASS_REAL_MEDIA_ADMISSION"
        or receipt.get("artifact_class") != "infrastructure_evidence"
        or receipt.get("claim_admission") != "NO_STAD_EFFICACY_CLAIM"
    ):
        raise C16RealVideoPreflightError("real-media receipt is not admitted infrastructure")
    unsigned = dict(receipt)
    stored_digest = unsigned.pop("receipt_sha256", None)
    if stored_digest != canonical_real_video_sha256(unsigned):
        raise C16RealVideoPreflightError("real-media receipt SHA-256 mismatch")
    policy = receipt.get("policy")
    if not isinstance(policy, Mapping) or (
        policy.get("real_multisports_media_only") is not True
        or policy.get("synthetic_video_used") is not False
        or policy.get("fine_action_labels_read") is not False
        or policy.get("ground_truth_tubes_read") is not False
        or policy.get("validation_or_heldout_media_read") is not False
    ):
        raise C16RealVideoPreflightError("real-media receipt policy is not label-safe")
    expected = select_real_video_preflight_records(split_manifest)
    records = receipt.get("records")
    if not isinstance(records, list) or len(records) != 2:
        raise C16RealVideoPreflightError("real-media receipt must contain two videos")
    for raw, selected in zip(records, expected, strict=True):
        if not isinstance(raw, Mapping):
            raise C16RealVideoPreflightError("real-media receipt record must be an object")
        if (
            raw.get("video_id") != selected["video_id"]
            or raw.get("coarse_theme") != selected["coarse_theme"]
            or raw.get("relative_path") != selected["media_member"]
            or not isinstance(raw.get("bytes"), int)
            or raw["bytes"] <= 0
            or not isinstance(raw.get("sha256"), str)
            or len(raw["sha256"]) != 64
            or not isinstance(raw.get("frame_count"), int)
            or raw["frame_count"] <= 0
            or not isinstance(raw.get("fps"), (int, float))
            or not math.isfinite(float(raw["fps"]))
            or float(raw["fps"]) <= 0.0
            or not isinstance(raw.get("sampled_rgb_sha256"), str)
            or len(raw["sampled_rgb_sha256"]) != 64
        ):
            raise C16RealVideoPreflightError("real-media identity/decode record mismatch")
        indices = raw.get("sample_indices")
        timestamps = raw.get("sample_timestamps_seconds")
        if not isinstance(indices, list) or tuple(indices) != uniform_sample_indices(
            raw["frame_count"], len(indices)
        ):
            raise C16RealVideoPreflightError("real-media sample indices changed")
        if not isinstance(timestamps, list) or len(timestamps) != len(indices):
            raise C16RealVideoPreflightError("real-media timestamps changed")
        if any(
            not isinstance(value, (int, float))
            or isinstance(value, bool)
            or not math.isfinite(float(value))
            or float(value) < 0.0
            for value in timestamps
        ):
            raise C16RealVideoPreflightError("real-media timestamps are malformed")
        timestamp_values = tuple(float(value) for value in timestamps)
        if any(
            right < left
            for left, right in zip(timestamp_values, timestamp_values[1:])
        ):
            raise C16RealVideoPreflightError("real-media timestamps are not monotonic")
        tolerance = max(0.05, 2.0 / float(raw["fps"]))
        if any(
            abs(timestamp - index / float(raw["fps"])) > tolerance
            for timestamp, index in zip(timestamp_values, indices, strict=True)
        ):
            raise C16RealVideoPreflightError(
                "real-media timestamps disagree with frame/FPS indexing"
            )


def load_admitted_real_video_frames(
    receipt: Mapping[str, Any],
    split_manifest: Mapping[str, Any],
    *,
    media_root: Path,
) -> tuple[DecodedRealVideo, DecodedRealVideo]:
    """Re-decode and rehash the admitted real pixels immediately before GPU use."""

    validate_real_video_media_receipt(receipt, split_manifest)
    decoded: list[DecodedRealVideo] = []
    for record in receipt["records"]:
        video = decode_real_video(
            media_root / record["relative_path"],
            video_id=record["video_id"],
            coarse_theme=record["coarse_theme"],
            sample_count=len(record["sample_indices"]),
        )
        observed = video.receipt_record(media_root.resolve())
        if observed != {
            key: record[key]
            for key in (
                "video_id",
                "coarse_theme",
                "relative_path",
                "bytes",
                "sha256",
                "frame_count",
                "fps",
                "resolution_hw",
                "sample_indices",
                "sample_timestamps_seconds",
                "sampled_rgb_sha256",
            )
        }:
            raise C16RealVideoPreflightError(
                f"real media changed after admission: {record['video_id']}"
            )
        decoded.append(video)
    return decoded[0], decoded[1]


def real_video_messages(
    video: DecodedRealVideo | None,
    *,
    coarse_theme: str,
    event_tokens: Sequence[str],
    reverse: bool = False,
) -> list[Mapping[str, Any]]:
    """Construct one query-free event-set conversation from admitted real pixels."""

    content: list[Mapping[str, Any]] = []
    if video is not None:
        frames = tuple(reversed(video.frames)) if reverse else video.frames
        content.append({"type": "video", "video": list(frames), "fps": video.fps})
    content.append(
        {
            "type": "text",
            "text": (
                f"Coarse sports theme: {coarse_theme}. Discover the unknown-size set "
                "of actor-centric events without receiving an action query or per-video "
                "action list. Write latent event evidence into these learned slots: "
                + " ".join(event_tokens)
            ),
        }
    )
    return [{"role": "user", "content": content}]


def prepare_processor_native_batch(
    processor: Any,
    process_vision_info: Any,
    conversations: Sequence[Sequence[Mapping[str, Any]]],
) -> Any:
    """Use the pinned Qwen utility's native multi-conversation padding path."""

    if not conversations:
        raise C16RealVideoPreflightError("native processor batch cannot be empty")
    texts = [
        processor.apply_chat_template(
            list(conversation), tokenize=False, add_generation_prompt=False
        )
        for conversation in conversations
    ]
    processed = process_vision_info(
        [list(conversation) for conversation in conversations],
        image_patch_size=16,
        return_video_kwargs=True,
        return_video_metadata=True,
    )
    if not isinstance(processed, tuple) or len(processed) != 3:
        raise C16RealVideoPreflightError("qwen-vl-utils returned an unsupported interface")
    image_inputs, raw_video_inputs, video_kwargs = processed
    video_inputs = raw_video_inputs
    video_metadata = None
    if raw_video_inputs is not None and raw_video_inputs and isinstance(raw_video_inputs[0], tuple):
        videos, metadata_values = zip(*raw_video_inputs)
        video_inputs = list(videos)
        video_metadata = list(metadata_values)
    kwargs: dict[str, Any] = {
        "text": texts,
        "images": image_inputs,
        "videos": video_inputs,
        "padding": True,
        "return_tensors": "pt",
        "do_resize": False,
    }
    if video_metadata is not None:
        kwargs["video_metadata"] = video_metadata
    kwargs.update(dict(video_kwargs or {}))
    result = processor(**kwargs)
    input_ids = result.get("input_ids") if isinstance(result, Mapping) else None
    attention_mask = result.get("attention_mask") if isinstance(result, Mapping) else None
    if input_ids is None or attention_mask is None or tuple(input_ids.shape) != tuple(
        attention_mask.shape
    ):
        raise C16RealVideoPreflightError("native processor returned invalid token tensors")
    if int(input_ids.shape[0]) != len(conversations):
        raise C16RealVideoPreflightError("native processor batch dimension changed")
    return result


class PhaseEvidenceJournal:
    """Persist observed metrics after every phase, including before gate failures."""

    def __init__(self, path: Path, initial: Mapping[str, Any]) -> None:
        self.path = path.resolve()
        self.payload: dict[str, Any] = dict(initial)
        self.payload.setdefault("schema_version", REAL_VIDEO_PREFLIGHT_EVIDENCE_SCHEMA_VERSION)
        self.payload.setdefault("artifact_class", "infrastructure_evidence")
        self.payload.setdefault("claim_admission", "NO_STAD_EFFICACY_CLAIM")
        self.payload.setdefault("phases", [])
        self.payload.setdefault("status", "RUNNING")
        self._persist()

    def _persist(self) -> None:
        unsigned = dict(self.payload)
        unsigned.pop("evidence_sha256", None)
        self.payload["evidence_sha256"] = canonical_real_video_sha256(unsigned)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps(self.payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
        with tempfile.NamedTemporaryFile(
            "w",
            encoding="utf-8",
            newline="\n",
            dir=self.path.parent,
            prefix=f".{self.path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary = Path(handle.name)
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(self.path)

    def record(self, name: str, observations: Mapping[str, Any]) -> None:
        if not name or any(phase.get("name") == name for phase in self.payload["phases"]):
            raise C16RealVideoPreflightError("phase names must be non-empty and unique")
        self.payload["phases"].append(
            {"name": name, "status": "PASS", "observations": dict(observations)}
        )
        self._persist()

    def fail(self, error: BaseException) -> None:
        self.payload["status"] = "FAIL"
        self.payload["error"] = {"type": type(error).__name__, "message": str(error)}
        self._persist()

    def complete(self, final: Mapping[str, Any] | None = None) -> None:
        self.payload["status"] = "PASS"
        if final is not None:
            self.payload["final"] = dict(final)
        self._persist()
