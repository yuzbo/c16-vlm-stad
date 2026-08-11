from __future__ import annotations

from copy import deepcopy
from hashlib import sha256
from pathlib import Path

import pytest

import c16_stad.result_admission as admission
from c16_stad.result_admission import (
    C16ResultAdmissionError,
    validate_result_admission_packet,
)


ROOT = Path(__file__).parents[1]
FIXTURE_ARTIFACT = ROOT / "schemas" / "c16-result-admission-v1.schema.json"


def _artifact(path: Path) -> dict[str, str]:
    return {
        "path": path.relative_to(ROOT).as_posix(),
        "sha256": sha256(path.read_bytes()).hexdigest(),
    }


@pytest.fixture(autouse=True)
def _pin_test_artifact_identities(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep public tests self-contained without redistributing licensed inputs."""

    digest = sha256(FIXTURE_ARTIFACT.read_bytes()).hexdigest()
    monkeypatch.setattr(admission, "PINNED_EVALUATOR_SHA256", digest)
    monkeypatch.setattr(admission, "PINNED_ANNOTATION_SHA256", digest)


def _packet(*, approved: bool = False) -> dict:
    generic = _artifact(FIXTURE_ARTIFACT)
    decision = "APPROVED" if approved else "PENDING_USER_APPROVAL"
    return {
        "schema_version": "c16.result-admission.v1",
        "run_id": "R053-C16A-S0",
        "prepared_at_utc": "2026-08-05T12:00:00Z",
        "request": {
            "evidence_class": "official_main_result",
            "comparison_scope": "controlled_validation",
            "temporal_protocol": "offline_full_video",
            "paper_destination": "controlled_validation_table",
        },
        "task": {
            "name": "spatio_temporal_action_detection",
            "spatial_tubes": True,
            "temporal_intervals": True,
            "fine_action_classes": True,
        },
        "identities": {
            "dataset": {
                "repository_id": "MCG-NJU/SportsAction",
                "revision": "01600ce7eabbf42a5ee7c82b82f49a11597b3a5f",
                "annotation": generic,
                "class_map": generic,
            },
            "split": {
                "name": "official_validation",
                "manifest": generic,
                "coverage": "complete",
                "expected_videos": 555,
                "selected_videos": 555,
                "heldout_test_accessed": False,
            },
            "evaluator": {
                "repository": "https://github.com/MCG-NJU/MultiSports",
                "commit": "a29e291c6000d0491eef539b346dc59e1a402eda",
                "entrypoint": "evaluate_multisports.py",
                "implementation": generic,
                "command": "python evaluate_multisports.py --frameAP --videoAP",
                "metrics": ["frameAP", "videoAP", "videoAP_all"],
            },
            "model": {
                "model_id": "Qwen/Qwen3-VL-8B-Instruct",
                "model_revision": "1" * 40,
                "processor_revision": "1" * 40,
                "checkpoint_manifest": generic,
                "environment": generic,
                "code_identity": generic,
                "config": generic,
            },
            "upstream": {
                "proposal_track_manifest": generic,
                "temporal_protocol": "offline_full_video",
                "future_horizon_frames": None,
            },
        },
        "supervision": {
            "ledger": generic,
            "firewall_report": generic,
            "firewall_tests_pass": True,
            "fine_target_entered_model_or_loss": False,
            "diagnostic_evaluator_isolated": True,
            "checkpoint_selection_source": "train_core_label_free_only",
        },
        "experiment": {
            "claim": "C16-A improves autonomous actor-event discovery under matched weak supervision.",
            "non_claims": ["No held-out test or leaderboard claim."],
            "baselines": [
                {
                    "id": baseline_id,
                    "config": generic,
                    "temporal_protocol": "offline_full_video",
                    "matched_budget": True,
                }
                for baseline_id in ("c16-b", "query-bank", "no-training-qwen")
            ],
            "seeds": [0, 1],
            "search_budget": {
                "max_configs": 4,
                "selection_rule": "frozen train-derived rule",
                "shared_with_baselines": True,
            },
            "compute": {"gpu_count": 1, "gpu_hours_cap": 32, "wall_minutes_cap": 1920},
            "stop_rules": ["Stop on non-finite loss or protocol leakage."],
            "outputs": {
                "prediction_dir": "artifacts/R053/predictions",
                "checkpoint_dir": "artifacts/R053/checkpoints",
                "log_dir": "artifacts/R053/logs",
                "normalized_result_path": "artifacts/R053/result.json",
            },
        },
        "authorization": {
            "decision": decision,
            "scope": "R053 frozen controlled-validation run only",
            "approved_by": "user" if approved else None,
            "approved_at_utc": "2026-08-05T12:01:00Z" if approved else None,
        },
        "post_run": {
            "started": False,
            "completed": False,
            "completed_videos": None,
            "per_seed": [],
            "official_evaluator_log": None,
            "normalized_result": None,
            "local_reproduction": {"status": "NOT_RUN", "artifact": None},
            "independent_integrity_audit": {"status": "NOT_RUN", "artifact": None},
        },
    }


def test_complete_official_packet_waits_for_explicit_authorization() -> None:
    audit = validate_result_admission_packet(_packet(), evidence_root=ROOT)
    assert audit.technical_pre_run_ready is True
    assert audit.pre_run_ready is False
    assert audit.status == "PRE_RUN_READY_PENDING_AUTHORIZATION"
    assert audit.blockers == ("USER_AUTHORIZATION_PENDING",)
    assert audit.paper_eligible is False


def test_approved_packet_reaches_pre_run_ready_but_is_not_yet_a_result() -> None:
    audit = validate_result_admission_packet(_packet(approved=True), evidence_root=ROOT)
    assert audit.pre_run_ready is True
    assert audit.execution_authorized is True
    assert audit.post_run_admitted is False
    assert audit.status == "PRE_RUN_READY"


def test_subset_cannot_be_promoted_to_official_main_result() -> None:
    packet = _packet(approved=True)
    packet["identities"]["split"].update(
        {"coverage": "subset", "selected_videos": 16}
    )
    audit = validate_result_admission_packet(packet, evidence_root=ROOT)
    assert audit.effective_evidence_class == "pilot_diagnostic"
    assert audit.technical_pre_run_ready is False
    assert audit.paper_eligible is False
    assert "OFFICIAL_RESULT_REQUIRES_COMPLETE_PINNED_VALIDATION" in audit.blockers


def test_unpinned_model_revision_and_missing_baselines_block_pre_run() -> None:
    packet = _packet(approved=True)
    packet["identities"]["model"]["model_revision"] = "latest00"
    packet["experiment"]["baselines"] = packet["experiment"]["baselines"][:1]
    audit = validate_result_admission_packet(packet, evidence_root=ROOT)
    assert "MODEL_OR_PROCESSOR_REVISION_NOT_IMMUTABLE" in audit.blockers
    assert "MANDATORY_MATCHED_BASELINES_MISSING" in audit.blockers
    assert audit.status == "BLOCKED_PRE_RUN"


def test_strict_causal_request_requires_zero_future_horizon() -> None:
    packet = _packet(approved=True)
    packet["request"]["temporal_protocol"] = "strict_causal"
    packet["identities"]["upstream"].update(
        {"temporal_protocol": "strict_causal", "future_horizon_frames": 1}
    )
    for baseline in packet["experiment"]["baselines"]:
        baseline["temporal_protocol"] = "strict_causal"
    audit = validate_result_admission_packet(packet, evidence_root=ROOT)
    assert "STRICT_CAUSAL_FUTURE_HORIZON_NOT_ZERO" in audit.blockers
    assert audit.pre_run_ready is False


def test_complete_post_run_with_all_hashes_is_paper_eligible() -> None:
    packet = _packet(approved=True)
    artifact = _artifact(FIXTURE_ARTIFACT)
    packet["post_run"] = {
        "started": True,
        "completed": True,
        "completed_videos": 555,
        "per_seed": [
            {
                "seed": seed,
                "checkpoint": artifact,
                "prediction": artifact,
                "run_log": artifact,
            }
            for seed in (0, 1)
        ],
        "official_evaluator_log": artifact,
        "normalized_result": artifact,
        "local_reproduction": {"status": "PASS", "artifact": artifact},
        "independent_integrity_audit": {"status": "PASS", "artifact": artifact},
    }
    audit = validate_result_admission_packet(packet, evidence_root=ROOT)
    assert audit.status == "POST_RUN_ADMITTED"
    assert audit.post_run_admitted is True
    assert audit.paper_eligible is True
    assert audit.blockers == ()


def test_failed_independent_audit_prevents_post_run_admission() -> None:
    packet = _packet(approved=True)
    artifact = _artifact(FIXTURE_ARTIFACT)
    packet["post_run"] = {
        "started": True,
        "completed": True,
        "completed_videos": 555,
        "per_seed": [
            {"seed": seed, "checkpoint": artifact, "prediction": artifact, "run_log": artifact}
            for seed in (0, 1)
        ],
        "official_evaluator_log": artifact,
        "normalized_result": artifact,
        "local_reproduction": {"status": "PASS", "artifact": artifact},
        "independent_integrity_audit": {"status": "FAIL", "artifact": artifact},
    }
    audit = validate_result_admission_packet(packet, evidence_root=ROOT)
    assert audit.status == "POST_RUN_NOT_ADMITTED"
    assert "INDEPENDENT_INTEGRITY_AUDIT_NOT_PASS" in audit.blockers
    assert audit.paper_eligible is False


def test_unstarted_run_cannot_claim_result_artifacts() -> None:
    packet = _packet(approved=True)
    packet["post_run"]["normalized_result"] = _artifact(FIXTURE_ARTIFACT)
    with pytest.raises(C16ResultAdmissionError, match="unstarted run"):
        validate_result_admission_packet(packet, evidence_root=ROOT)


def test_input_artifact_hash_mismatch_fails_closed() -> None:
    packet = _packet()
    packet["identities"]["model"]["config"]["sha256"] = "1" * 64
    with pytest.raises(C16ResultAdmissionError, match="SHA-256 mismatch"):
        validate_result_admission_packet(packet, evidence_root=ROOT)
