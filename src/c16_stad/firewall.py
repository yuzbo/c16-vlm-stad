"""Fail-closed supervision ledger for C16 training and diagnostics."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import re
from typing import Any, Mapping, Sequence

from .contract import C16ContractError


class DatasetSplit(str, Enum):
    TRAIN = "train"
    TRAIN_DIAGNOSTIC = "train_diagnostic"
    OFFICIAL_VALIDATION = "official_validation"
    HELDOUT_TEST = "heldout_test"


class AccessPurpose(str, Enum):
    MODEL_INPUT = "model_input"
    TRAINING_LOSS = "training_loss"
    PSEUDO_LABEL = "pseudo_label"
    ISOLATED_EVALUATION = "isolated_evaluation"


class FieldSource(str, Enum):
    RAW_VIDEO = "raw_video"
    COARSE_THEME = "coarse_theme"
    EXTERNAL_PERSON_TRACK = "external_person_track"
    PRETRAINED_VIDEO_LLM = "pretrained_video_llm"
    ONTOLOGY_TEXT = "ontology_text"
    SELF_GENERATED_EVENT = "self_generated_event"
    COUNTERFACTUAL = "counterfactual"
    TARGET_ACTION_LABEL = "target_action_label"
    TARGET_GEOMETRY_GT = "target_geometry_gt"
    TARGET_INSTANCE_GT = "target_instance_gt"
    TARGET_STATUS_GT = "target_status_gt"


TARGET_SUPERVISION_SOURCES = frozenset(
    {
        FieldSource.TARGET_ACTION_LABEL,
        FieldSource.TARGET_GEOMETRY_GT,
        FieldSource.TARGET_INSTANCE_GT,
        FieldSource.TARGET_STATUS_GT,
    }
)


class LabelFirewallError(C16ContractError):
    """Raised when target labels or sealed splits cross an allowed boundary."""


@dataclass(frozen=True)
class SupervisionField:
    name: str
    source: FieldSource

    def __post_init__(self) -> None:
        if not self.name:
            raise LabelFirewallError("supervision field name must be non-empty")
        if not isinstance(self.source, FieldSource):
            raise LabelFirewallError("supervision field source must be a FieldSource")


@dataclass(frozen=True)
class AccessManifest:
    """Explicitly states which information a computation is about to consume."""

    split: DatasetSplit
    purpose: AccessPurpose
    fields: tuple[SupervisionField, ...]
    method_frozen: bool = False
    isolated_evaluator: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.split, DatasetSplit):
            raise LabelFirewallError("split must be a DatasetSplit")
        if not isinstance(self.purpose, AccessPurpose):
            raise LabelFirewallError("purpose must be an AccessPurpose")
        if not self.fields:
            raise LabelFirewallError("access manifest must contain at least one field")
        names = tuple(field.name for field in self.fields)
        if len(set(names)) != len(names):
            raise LabelFirewallError("access manifest field names must be unique")
        self.validate()

    def validate(self) -> None:
        if self.split is DatasetSplit.HELDOUT_TEST:
            raise LabelFirewallError(
                "held-out test access is sealed under the current C16 contract"
            )

        target_fields = tuple(
            field for field in self.fields if field.source in TARGET_SUPERVISION_SOURCES
        )
        training_purposes = {
            AccessPurpose.MODEL_INPUT,
            AccessPurpose.TRAINING_LOSS,
            AccessPurpose.PSEUDO_LABEL,
        }
        if self.purpose in training_purposes and target_fields:
            names = ", ".join(field.name for field in target_fields)
            raise LabelFirewallError(
                f"target supervision cannot enter {self.purpose.value}: {names}"
            )

        if self.split is DatasetSplit.TRAIN and target_fields:
            raise LabelFirewallError(
                "target supervision is permitted only in the isolated train diagnostic evaluator"
            )

        if self.split is DatasetSplit.TRAIN_DIAGNOSTIC:
            if self.purpose is not AccessPurpose.ISOLATED_EVALUATION:
                raise LabelFirewallError(
                    "train-diagnostic videos are reserved for isolated evaluation"
                )
            if not self.isolated_evaluator:
                raise LabelFirewallError(
                    "train-diagnostic access requires isolated_evaluator=True"
                )

        if self.split is DatasetSplit.OFFICIAL_VALIDATION:
            if self.purpose is not AccessPurpose.ISOLATED_EVALUATION:
                raise LabelFirewallError(
                    "official validation is evaluation-only after method freeze"
                )
            if not self.method_frozen or not self.isolated_evaluator:
                raise LabelFirewallError(
                    "official validation requires a frozen method and isolated evaluator"
                )


_FORBIDDEN_NORMALIZED_KEYS = frozenset(
    {
        "actionlabel",
        "actionlabels",
        "actionclass",
        "actionclasses",
        "classid",
        "classids",
        "gtbox",
        "gtboxes",
        "gttube",
        "gttubes",
        "gtspan",
        "gtspans",
        "instanceid",
        "instanceids",
        "actionstatus",
        "gtstatus",
        "label",
        "labels",
        "target",
        "targets",
        "annotation",
        "annotations",
    }
)
_SPLIT_KEYS = frozenset({"split", "datasetsplit", "part"})
_SEALED_SPLIT_VALUES = frozenset(
    {"val", "validation", "officialvalidation", "test", "heldout", "heldouttest"}
)


def _normalize_token(value: Any) -> str:
    return re.sub(r"[^a-z0-9]", "", str(value).lower())


def assert_label_free_training_metadata(payload: Any) -> None:
    """Audit JSON-like model metadata for common target-label leakage.

    Video tensors are intentionally outside this helper.  Every structured
    metadata object crossing the training boundary should be audited here and
    declared separately in :class:`AccessManifest`.
    """

    def visit(value: Any, path: str) -> None:
        if isinstance(value, Mapping):
            for raw_key, child in value.items():
                key = _normalize_token(raw_key)
                child_path = f"{path}.{raw_key}" if path else str(raw_key)
                if (
                    key in _FORBIDDEN_NORMALIZED_KEYS
                    or key.startswith("gt")
                    or "groundtruth" in key
                ):
                    raise LabelFirewallError(
                        f"forbidden target-label metadata key at {child_path}"
                    )
                if key in _SPLIT_KEYS and _normalize_token(child) in _SEALED_SPLIT_VALUES:
                    raise LabelFirewallError(
                        f"sealed validation/test split declared at {child_path}"
                    )
                visit(child, child_path)
            return
        if isinstance(value, Sequence) and not isinstance(
            value, (str, bytes, bytearray)
        ):
            for index, child in enumerate(value):
                visit(child, f"{path}[{index}]")
            return
        if value is None or isinstance(value, (str, bytes, bytearray, bool, int, float)):
            return
        raise LabelFirewallError(
            f"unsupported metadata object at {path or '<root>'}: {type(value).__name__}"
        )

    visit(payload, "")
