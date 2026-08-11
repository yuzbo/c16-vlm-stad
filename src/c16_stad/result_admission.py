"""Machine-enforced two-phase admission for C16 experiment results."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import re
from typing import Any, Iterable, Mapping, Sequence

from jsonschema import Draft202012Validator, FormatChecker


RESULT_ADMISSION_SCHEMA_VERSION = "c16.result-admission.v1"
RESULT_ADMISSION_SCHEMA_PATH = "schemas/c16-result-admission-v1.schema.json"
PINNED_EVALUATOR_SHA256 = (
    "8d908e84764239c8ebec20dac631ec1ebc3181b31f83b7b4b7f3cced90f8638f"
)
PINNED_ANNOTATION_SHA256 = (
    "e6579fb0986713c0a681dd0abef2475eedb416915706b69c3e8580f501a46942"
)
PINNED_VALIDATION_VIDEOS = 555
_SHA256_ZERO = "0" * 64
_OFFICIAL_BASELINES = frozenset({"c16-b", "query-bank", "no-training-qwen"})


class C16ResultAdmissionError(ValueError):
    """Raised when an admission manifest is structurally or cryptographically invalid."""


def canonical_result_admission_sha256(payload: Mapping[str, Any]) -> str:
    encoded = json.dumps(
        payload, ensure_ascii=False, separators=(",", ":"), sort_keys=True
    ).encode("utf-8")
    return sha256(encoded).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _mapping(value: Any, field: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise C16ResultAdmissionError(f"{field} must be an object")
    return value


def _sequence(value: Any, field: str) -> Sequence[Any]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes, bytearray)):
        raise C16ResultAdmissionError(f"{field} must be an array")
    return value


def _safe_path(root: Path, relative: Any, field: str, *, must_exist: bool) -> Path:
    if not isinstance(relative, str) or not relative:
        raise C16ResultAdmissionError(f"{field} must be a non-empty relative path")
    candidate_relative = Path(relative)
    if candidate_relative.is_absolute() or ".." in candidate_relative.parts:
        raise C16ResultAdmissionError(f"{field} escapes the evidence root")
    candidate = (root / candidate_relative).resolve()
    try:
        candidate.relative_to(root)
    except ValueError as exc:
        raise C16ResultAdmissionError(f"{field} escapes the evidence root") from exc
    if must_exist and not candidate.is_file():
        raise C16ResultAdmissionError(f"{field} does not exist")
    return candidate


def _verify_artifact(root: Path, raw: Any, field: str) -> None:
    artifact = _mapping(raw, field)
    digest = artifact.get("sha256")
    if digest == _SHA256_ZERO:
        raise C16ResultAdmissionError(f"{field}.sha256 cannot be a placeholder")
    path = _safe_path(root, artifact.get("path"), f"{field}.path", must_exist=True)
    if _sha256_file(path) != digest:
        raise C16ResultAdmissionError(f"{field} SHA-256 mismatch")


def _validate_schema(packet: Mapping[str, Any], root: Path) -> None:
    schema_path = root / RESULT_ADMISSION_SCHEMA_PATH
    if not schema_path.is_file():
        raise C16ResultAdmissionError("result-admission JSON Schema is missing")
    try:
        schema = json.loads(schema_path.read_text(encoding="utf-8"))
        errors = sorted(
            Draft202012Validator(schema, format_checker=FormatChecker()).iter_errors(packet),
            key=lambda error: tuple(str(part) for part in error.absolute_path),
        )
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, TypeError) as exc:
        raise C16ResultAdmissionError("result-admission JSON Schema is invalid") from exc
    if errors:
        first = errors[0]
        location = ".".join(str(part) for part in first.absolute_path) or "<root>"
        raise C16ResultAdmissionError(
            f"result-admission schema violation at {location}: {first.message}"
        )


def _all_pre_run_artifacts(packet: Mapping[str, Any]) -> Iterable[tuple[Any, str]]:
    identities = _mapping(packet["identities"], "identities")
    dataset = _mapping(identities["dataset"], "identities.dataset")
    split = _mapping(identities["split"], "identities.split")
    dataset = _mapping(identities["dataset"], "identities.dataset")
    evaluator = _mapping(identities["evaluator"], "identities.evaluator")
    model = _mapping(identities["model"], "identities.model")
    upstream = _mapping(identities["upstream"], "identities.upstream")
    supervision = _mapping(packet["supervision"], "supervision")
    for value, field in (
        (dataset["annotation"], "identities.dataset.annotation"),
        (dataset["class_map"], "identities.dataset.class_map"),
        (split["manifest"], "identities.split.manifest"),
        (evaluator["implementation"], "identities.evaluator.implementation"),
        (model["checkpoint_manifest"], "identities.model.checkpoint_manifest"),
        (model["environment"], "identities.model.environment"),
        (model["code_identity"], "identities.model.code_identity"),
        (model["config"], "identities.model.config"),
        (upstream["proposal_track_manifest"], "identities.upstream.proposal_track_manifest"),
        (supervision["ledger"], "supervision.ledger"),
        (supervision["firewall_report"], "supervision.firewall_report"),
    ):
        yield value, field
    experiment = _mapping(packet["experiment"], "experiment")
    for index, raw in enumerate(_sequence(experiment["baselines"], "experiment.baselines")):
        baseline = _mapping(raw, f"experiment.baselines[{index}]")
        yield baseline["config"], f"experiment.baselines[{index}].config"


def _all_post_run_artifacts(packet: Mapping[str, Any]) -> Iterable[tuple[Any, str]]:
    post = _mapping(packet["post_run"], "post_run")
    for index, raw in enumerate(_sequence(post["per_seed"], "post_run.per_seed")):
        seed = _mapping(raw, f"post_run.per_seed[{index}]")
        for key in ("checkpoint", "prediction", "run_log"):
            yield seed[key], f"post_run.per_seed[{index}].{key}"
    for key in ("official_evaluator_log", "normalized_result"):
        if post[key] is not None:
            yield post[key], f"post_run.{key}"
    for key in ("local_reproduction", "independent_integrity_audit"):
        check = _mapping(post[key], f"post_run.{key}")
        if check["artifact"] is not None:
            yield check["artifact"], f"post_run.{key}.artifact"


@dataclass(frozen=True)
class ResultAdmissionAudit:
    packet_sha256: str
    requested_evidence_class: str
    effective_evidence_class: str
    technical_pre_run_ready: bool
    pre_run_ready: bool
    execution_authorized: bool
    post_run_admitted: bool
    paper_eligible: bool
    status: str
    blockers: tuple[str, ...]

    def to_mapping(self) -> Mapping[str, Any]:
        return {
            "schema_version": "c16.result-admission-audit.v1",
            "packet_sha256": self.packet_sha256,
            "requested_evidence_class": self.requested_evidence_class,
            "effective_evidence_class": self.effective_evidence_class,
            "technical_pre_run_ready": self.technical_pre_run_ready,
            "pre_run_ready": self.pre_run_ready,
            "execution_authorized": self.execution_authorized,
            "post_run_admitted": self.post_run_admitted,
            "paper_eligible": self.paper_eligible,
            "status": self.status,
            "blockers": list(self.blockers),
        }


def validate_result_admission_packet(
    packet: Mapping[str, Any],
    *,
    evidence_root: str | Path,
) -> ResultAdmissionAudit:
    """Validate immutable inputs and compute PRE/POST admission without trusting status."""

    root = Path(evidence_root).resolve()
    if not root.is_dir():
        raise C16ResultAdmissionError("evidence_root must be an existing directory")
    _validate_schema(packet, root)
    for artifact, field in _all_pre_run_artifacts(packet):
        _verify_artifact(root, artifact, field)

    request = _mapping(packet["request"], "request")
    identities = _mapping(packet["identities"], "identities")
    dataset = _mapping(identities["dataset"], "identities.dataset")
    split = _mapping(identities["split"], "identities.split")
    evaluator = _mapping(identities["evaluator"], "identities.evaluator")
    model = _mapping(identities["model"], "identities.model")
    upstream = _mapping(identities["upstream"], "identities.upstream")
    experiment = _mapping(packet["experiment"], "experiment")
    authorization = _mapping(packet["authorization"], "authorization")
    post = _mapping(packet["post_run"], "post_run")

    requested = str(request["evidence_class"])
    effective = requested
    blockers: list[str] = []
    if dataset["annotation"]["sha256"] != PINNED_ANNOTATION_SHA256:
        blockers.append("PINNED_ANNOTATION_IDENTITY_MISMATCH")
    full_split = bool(
        split["coverage"] == "complete"
        and split["selected_videos"] == split["expected_videos"]
    )
    controlled_official = bool(
        requested == "official_main_result"
        and request["comparison_scope"] == "controlled_validation"
        and split["name"] == "official_validation"
        and split["expected_videos"] == PINNED_VALIDATION_VIDEOS
        and full_split
    )
    if requested == "official_main_result" and not controlled_official:
        effective = (
            "secondary_non_comparable"
            if split["name"] == "external_benchmark"
            else "pilot_diagnostic"
        )
        blockers.append("OFFICIAL_RESULT_REQUIRES_COMPLETE_PINNED_VALIDATION")
    if request["comparison_scope"] == "external_benchmark":
        effective = "secondary_non_comparable"
        blockers.append("EXTERNAL_BENCHMARK_PROTOCOL_NOT_ADMITTED")
    if split["selected_videos"] > split["expected_videos"]:
        blockers.append("SPLIT_SELECTED_COUNT_EXCEEDS_EXPECTED")

    if evaluator["implementation"]["sha256"] != PINNED_EVALUATOR_SHA256:
        blockers.append("OFFICIAL_EVALUATOR_IDENTITY_MISMATCH")
    if request["paper_destination"] == "controlled_validation_table" and not controlled_official:
        blockers.append("PAPER_DESTINATION_EXCEEDS_EVIDENCE_CLASS")
    if controlled_official and request["paper_destination"] != "controlled_validation_table":
        blockers.append("OFFICIAL_RESULT_PAPER_DESTINATION_NOT_FROZEN")

    if re.fullmatch(r"[0-9a-f]{40,64}", str(model["model_revision"]).lower()) is None or re.fullmatch(
        r"[0-9a-f]{40,64}", str(model["processor_revision"]).lower()
    ) is None:
        blockers.append("MODEL_OR_PROCESSOR_REVISION_NOT_IMMUTABLE")

    temporal_protocol = request["temporal_protocol"]
    if upstream["temporal_protocol"] != temporal_protocol:
        blockers.append("UPSTREAM_TEMPORAL_PROTOCOL_MISMATCH")
    if temporal_protocol == "strict_causal" and upstream["future_horizon_frames"] != 0:
        blockers.append("STRICT_CAUSAL_FUTURE_HORIZON_NOT_ZERO")
    baseline_ids: list[str] = []
    for raw in experiment["baselines"]:
        baseline = _mapping(raw, "experiment.baselines[]")
        baseline_ids.append(str(baseline["id"]))
        if baseline["temporal_protocol"] != temporal_protocol:
            blockers.append("BASELINE_TEMPORAL_PROTOCOL_MISMATCH")
    if len(set(baseline_ids)) != len(baseline_ids):
        blockers.append("DUPLICATE_BASELINE_ID")
    if controlled_official and not _OFFICIAL_BASELINES.issubset(baseline_ids):
        blockers.append("MANDATORY_MATCHED_BASELINES_MISSING")

    output_values = tuple(_mapping(experiment["outputs"], "experiment.outputs").values())
    if len(set(output_values)) != len(output_values):
        blockers.append("ARTIFACT_DESTINATIONS_NOT_DISTINCT")
    for key, value in _mapping(experiment["outputs"], "experiment.outputs").items():
        _safe_path(root, value, f"experiment.outputs.{key}", must_exist=False)

    technical_blockers = tuple(blockers)
    technical_ready = not technical_blockers
    decision = authorization["decision"]
    execution_authorized = bool(technical_ready and decision == "APPROVED")
    pre_run_ready = execution_authorized
    if decision == "PENDING_USER_APPROVAL":
        blockers.append("USER_AUTHORIZATION_PENDING")
    elif decision == "REJECTED":
        blockers.append("USER_AUTHORIZATION_REJECTED")

    post_admitted = False
    if post["started"]:
        if not execution_authorized:
            blockers.append("RUN_STARTED_WITHOUT_PRE_RUN_READY")
        if not post["completed"]:
            blockers.append("FULL_SPLIT_RUN_INCOMPLETE")
        else:
            for artifact, field in _all_post_run_artifacts(packet):
                _verify_artifact(root, artifact, field)
            planned_seeds = tuple(experiment["seeds"])
            observed_seeds = tuple(record["seed"] for record in post["per_seed"])
            if set(observed_seeds) != set(planned_seeds) or len(observed_seeds) != len(
                planned_seeds
            ):
                blockers.append("PER_SEED_ARTIFACTS_INCOMPLETE")
            if post["completed_videos"] != split["selected_videos"]:
                blockers.append("FULL_SPLIT_COMPLETION_COUNT_MISMATCH")
            if post["official_evaluator_log"] is None or post["normalized_result"] is None:
                blockers.append("OFFICIAL_RESULT_OR_RAW_LOG_MISSING")
            for key, blocker in (
                ("local_reproduction", "LOCAL_REPRODUCTION_NOT_PASS"),
                ("independent_integrity_audit", "INDEPENDENT_INTEGRITY_AUDIT_NOT_PASS"),
            ):
                check = _mapping(post[key], f"post_run.{key}")
                if check["status"] != "PASS" or check["artifact"] is None:
                    blockers.append(blocker)
            post_admitted = bool(
                controlled_official
                and execution_authorized
                and not blockers
                and effective == "official_main_result"
            )
    else:
        if post["completed"] or post["completed_videos"] is not None or post["per_seed"]:
            raise C16ResultAdmissionError("unstarted run cannot claim completed artifacts")
        if post["official_evaluator_log"] is not None or post["normalized_result"] is not None:
            raise C16ResultAdmissionError("unstarted run cannot claim result artifacts")
        for key in ("local_reproduction", "independent_integrity_audit"):
            check = _mapping(post[key], f"post_run.{key}")
            if check["status"] != "NOT_RUN" or check["artifact"] is not None:
                raise C16ResultAdmissionError("unstarted run cannot claim post-run checks")

    paper_eligible = bool(post_admitted and effective == "official_main_result")
    if post_admitted:
        status = "POST_RUN_ADMITTED"
    elif post["started"]:
        status = "POST_RUN_NOT_ADMITTED"
    elif pre_run_ready:
        status = "PRE_RUN_READY"
    elif technical_ready and decision == "PENDING_USER_APPROVAL":
        status = "PRE_RUN_READY_PENDING_AUTHORIZATION"
    else:
        status = "BLOCKED_PRE_RUN"
    return ResultAdmissionAudit(
        packet_sha256=canonical_result_admission_sha256(packet),
        requested_evidence_class=requested,
        effective_evidence_class=effective,
        technical_pre_run_ready=technical_ready,
        pre_run_ready=pre_run_ready,
        execution_authorized=execution_authorized,
        post_run_admitted=post_admitted,
        paper_eligible=paper_eligible,
        status=status,
        blockers=tuple(dict.fromkeys(blockers)),
    )
