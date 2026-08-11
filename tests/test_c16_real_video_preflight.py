from __future__ import annotations

from copy import deepcopy
import importlib.util
import json
from pathlib import Path

import pytest

from c16_stad.real_video_manifest import (
    build_real_video_split_manifest,
    canonical_real_video_sha256,
    select_real_video_preflight_records,
)
from c16_stad.real_video_preflight import (
    C16RealVideoPreflightError,
    DecodedRealVideo,
    PhaseEvidenceJournal,
    prepare_processor_native_batch,
    real_video_messages,
    uniform_sample_indices,
    validate_real_video_media_receipt,
)
from test_c16_real_video_manifest import TrainOnlyPoisonMapping, _official_video_ids


class FakeTensor:
    def __init__(self, shape: tuple[int, ...]) -> None:
        self.shape = shape


class FakeProcessor:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    def apply_chat_template(self, conversation, **kwargs):
        assert kwargs == {"tokenize": False, "add_generation_prompt": False}
        return f"conversation-{len(conversation)}"

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        batch = len(kwargs["text"])
        return {
            "input_ids": FakeTensor((batch, 13)),
            "attention_mask": FakeTensor((batch, 13)),
        }


def _manifest() -> dict:
    return dict(
        build_real_video_split_manifest(TrainOnlyPoisonMapping(_official_video_ids()))
    )


def _receipt(manifest: dict) -> dict:
    records = []
    for index, selected in enumerate(select_real_video_preflight_records(manifest)):
        frame_count = 10 + index
        indices = uniform_sample_indices(frame_count, 4)
        records.append(
            {
                "video_id": selected["video_id"],
                "coarse_theme": selected["coarse_theme"],
                "relative_path": selected["media_member"],
                "bytes": 1000 + index,
                "sha256": f"{index + 1:x}" * 64,
                "frame_count": frame_count,
                "fps": 25.0,
                "resolution_hw": [240, 320],
                "sample_indices": list(indices),
                "sample_timestamps_seconds": [value / 25.0 for value in indices],
                "sampled_rgb_sha256": f"{index + 3:x}" * 64,
            }
        )
    receipt = {
        "schema_version": "c16.real-video-media-receipt.v1",
        "status": "PASS_REAL_MEDIA_ADMISSION",
        "artifact_class": "infrastructure_evidence",
        "claim_admission": "NO_STAD_EFFICACY_CLAIM",
        "source": {
            "split_manifest_path": "experiments/c16/manifests/split.json",
            "split_manifest_file_sha256": "a" * 64,
            "split_manifest_sha256": manifest["manifest_sha256"],
            "selection_rule": "lowest-hash train-core video from each of first two lexicographic sports",
        },
        "decode": {
            "implementation": "decord.VideoReader",
            "sample_count_per_video": 4,
            "sample_rule": "endpoint-inclusive integer uniform indices",
            "timestamp_source": "decord.get_frame_timestamp",
        },
        "records": records,
        "policy": {
            "real_multisports_media_only": True,
            "synthetic_video_used": False,
            "fine_action_labels_read": False,
            "ground_truth_tubes_read": False,
            "validation_or_heldout_media_read": False,
            "eligible_for_paper_performance_table": False,
        },
        "runtime": {"hostname": "unit-test", "python_pid": 1},
    }
    receipt["receipt_sha256"] = canonical_real_video_sha256(receipt)
    return receipt


@pytest.mark.parametrize(
    ("frame_count", "sample_count", "expected"),
    [
        (1, 1, (0,)),
        (4, 4, (0, 1, 2, 3)),
        (10, 4, (0, 3, 6, 9)),
        (11, 4, (0, 3, 6, 10)),
    ],
)
def test_uniform_sample_indices_are_deterministic_and_endpoint_inclusive(
    frame_count: int, sample_count: int, expected: tuple[int, ...]
) -> None:
    assert uniform_sample_indices(frame_count, sample_count) == expected


@pytest.mark.parametrize("frame_count,sample_count", [(0, 1), (2, 0), (2, 3)])
def test_uniform_sample_indices_fail_outside_real_frame_bounds(
    frame_count: int, sample_count: int
) -> None:
    with pytest.raises(C16RealVideoPreflightError, match="within the real frame count"):
        uniform_sample_indices(frame_count, sample_count)


def test_receipt_binds_exact_two_train_core_identities_and_rejects_tampering() -> None:
    manifest = _manifest()
    receipt = _receipt(manifest)
    validate_real_video_media_receipt(receipt, manifest)
    assert [record["coarse_theme"] for record in receipt["records"]] == [
        "aerobic_gymnastics",
        "basketball",
    ]

    tampered = deepcopy(receipt)
    tampered["records"][0]["video_id"] = "aerobic_gymnastics/not_selected"
    tampered.pop("receipt_sha256")
    tampered["receipt_sha256"] = canonical_real_video_sha256(tampered)
    with pytest.raises(C16RealVideoPreflightError, match="identity/decode"):
        validate_real_video_media_receipt(tampered, manifest)


def test_receipt_rejects_nonpass_status_and_malformed_timestamps() -> None:
    manifest = _manifest()
    receipt = _receipt(manifest)

    nonpass = deepcopy(receipt)
    nonpass["status"] = "FAIL"
    nonpass.pop("receipt_sha256")
    nonpass["receipt_sha256"] = canonical_real_video_sha256(nonpass)
    with pytest.raises(C16RealVideoPreflightError, match="not admitted infrastructure"):
        validate_real_video_media_receipt(nonpass, manifest)

    nonmonotonic = deepcopy(receipt)
    nonmonotonic["records"][0]["sample_timestamps_seconds"][2] = -1.0
    nonmonotonic.pop("receipt_sha256")
    nonmonotonic["receipt_sha256"] = canonical_real_video_sha256(nonmonotonic)
    with pytest.raises(C16RealVideoPreflightError, match="timestamps are malformed"):
        validate_real_video_media_receipt(nonmonotonic, manifest)


def test_processor_native_batch_uses_one_batched_qwen_utility_call() -> None:
    processor = FakeProcessor()
    conversations = [
        [{"role": "user", "content": [{"type": "video", "video": [object()]}]}],
        [{"role": "user", "content": [{"type": "video", "video": [object()]}]}],
    ]
    vision_calls: list[object] = []

    def process_vision_info(value, **kwargs):
        vision_calls.append(value)
        assert kwargs == {
            "image_patch_size": 16,
            "return_video_kwargs": True,
            "return_video_metadata": True,
        }
        return None, [("video-0", "metadata-0"), ("video-1", "metadata-1")], {
            "do_sample_frames": False
        }

    batch = prepare_processor_native_batch(processor, process_vision_info, conversations)
    assert batch["input_ids"].shape == (2, 13)
    assert len(vision_calls) == 1
    assert len(processor.calls) == 1
    call = processor.calls[0]
    assert call["text"] == ["conversation-1", "conversation-1"]
    assert call["videos"] == ["video-0", "video-1"]
    assert call["video_metadata"] == ["metadata-0", "metadata-1"]
    assert call["padding"] is True


def test_real_video_prompt_contains_no_per_video_action_query_or_class_list() -> None:
    video = DecodedRealVideo(
        video_id="basketball/v_real",
        coarse_theme="basketball",
        media_path=Path("basketball/v_real.mp4"),
        media_bytes=123,
        media_sha256="1" * 64,
        frame_count=20,
        fps=25.0,
        width=320,
        height=240,
        sample_indices=(0, 19),
        sample_timestamps_seconds=(0.0, 0.76),
        sampled_rgb_sha256="2" * 64,
        frames=("real-frame-0", "real-frame-19"),
    )
    messages = real_video_messages(
        video,
        coarse_theme="basketball",
        event_tokens=("<|event_00|>", "<|event_01|>"),
    )
    text = messages[0]["content"][1]["text"]
    assert "without receiving an action query" in text
    assert "action list" in text
    assert "pass" not in text.lower()
    assert messages[0]["content"][0]["video"] == ["real-frame-0", "real-frame-19"]


def test_phase_journal_persists_observations_before_failure(tmp_path: Path) -> None:
    path = tmp_path / "evidence.json"
    journal = PhaseEvidenceJournal(path, {"run_id": "R052R"})
    journal.record("native_batch", {"padding_max_abs": 0.123})
    journal.fail(C16RealVideoPreflightError("frozen threshold exceeded"))

    persisted = json.loads(path.read_text(encoding="utf-8"))
    assert persisted["status"] == "FAIL"
    assert persisted["phases"] == [
        {
            "name": "native_batch",
            "status": "PASS",
            "observations": {"padding_max_abs": 0.123},
        }
    ]
    assert persisted["error"]["message"] == "frozen threshold exceeded"
    stored = persisted.pop("evidence_sha256")
    assert stored == canonical_real_video_sha256(persisted)


def test_media_admission_writer_refuses_to_overwrite_receipt(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[1]
    script_path = root / "scripts/c16_admit_real_preflight_media.py"
    spec = importlib.util.spec_from_file_location("c16_admit_real_media_test", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    output = tmp_path / "receipt.json"
    module._atomic_json(output, {"status": "PASS"})
    with pytest.raises(FileExistsError, match="overwrite refused"):
        module._atomic_json(output, {"status": "REPLACED"})
    assert json.loads(output.read_text(encoding="utf-8")) == {"status": "PASS"}
