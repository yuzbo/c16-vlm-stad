from __future__ import annotations

import pytest

from c16_stad.firewall import (
    AccessManifest,
    AccessPurpose,
    DatasetSplit,
    FieldSource,
    LabelFirewallError,
    SupervisionField,
    assert_label_free_training_metadata,
)


def _field(name: str, source: FieldSource) -> SupervisionField:
    return SupervisionField(name=name, source=source)


def test_main_training_allows_only_disclosed_label_free_sources() -> None:
    manifest = AccessManifest(
        split=DatasetSplit.TRAIN,
        purpose=AccessPurpose.MODEL_INPUT,
        fields=(
            _field("video", FieldSource.RAW_VIDEO),
            _field("coarse_theme", FieldSource.COARSE_THEME),
            _field("person_tracks", FieldSource.EXTERNAL_PERSON_TRACK),
            _field("ontology", FieldSource.ONTOLOGY_TEXT),
        ),
    )
    assert manifest.split is DatasetSplit.TRAIN


@pytest.mark.parametrize(
    "purpose",
    [
        AccessPurpose.MODEL_INPUT,
        AccessPurpose.TRAINING_LOSS,
        AccessPurpose.PSEUDO_LABEL,
    ],
)
def test_target_action_or_geometry_cannot_enter_training(purpose: AccessPurpose) -> None:
    with pytest.raises(LabelFirewallError, match="target supervision"):
        AccessManifest(
            split=DatasetSplit.TRAIN,
            purpose=purpose,
            fields=(
                _field("video", FieldSource.RAW_VIDEO),
                _field("action_class", FieldSource.TARGET_ACTION_LABEL),
                _field("tube", FieldSource.TARGET_GEOMETRY_GT),
            ),
        )


def test_train_diagnostic_gt_is_evaluator_only() -> None:
    fields = (
        _field("prediction", FieldSource.SELF_GENERATED_EVENT),
        _field("held_back_gt_tube", FieldSource.TARGET_GEOMETRY_GT),
    )
    accepted = AccessManifest(
        split=DatasetSplit.TRAIN_DIAGNOSTIC,
        purpose=AccessPurpose.ISOLATED_EVALUATION,
        fields=fields,
        isolated_evaluator=True,
    )
    assert accepted.isolated_evaluator is True

    with pytest.raises(LabelFirewallError, match="reserved"):
        AccessManifest(
            split=DatasetSplit.TRAIN_DIAGNOSTIC,
            purpose=AccessPurpose.MODEL_INPUT,
            fields=(_field("video", FieldSource.RAW_VIDEO),),
        )


def test_official_validation_requires_freeze_and_isolated_evaluator() -> None:
    fields = (
        _field("prediction", FieldSource.SELF_GENERATED_EVENT),
        _field("validation_gt", FieldSource.TARGET_INSTANCE_GT),
    )
    with pytest.raises(LabelFirewallError, match="frozen method"):
        AccessManifest(
            split=DatasetSplit.OFFICIAL_VALIDATION,
            purpose=AccessPurpose.ISOLATED_EVALUATION,
            fields=fields,
            isolated_evaluator=True,
            method_frozen=False,
        )
    accepted = AccessManifest(
        split=DatasetSplit.OFFICIAL_VALIDATION,
        purpose=AccessPurpose.ISOLATED_EVALUATION,
        fields=fields,
        isolated_evaluator=True,
        method_frozen=True,
    )
    assert accepted.method_frozen is True


def test_heldout_test_is_unconditionally_sealed() -> None:
    with pytest.raises(LabelFirewallError, match="held-out test"):
        AccessManifest(
            split=DatasetSplit.HELDOUT_TEST,
            purpose=AccessPurpose.ISOLATED_EVALUATION,
            fields=(_field("video", FieldSource.RAW_VIDEO),),
            method_frozen=True,
            isolated_evaluator=True,
        )


def test_metadata_scanner_rejects_nested_labels_and_sealed_splits() -> None:
    assert_label_free_training_metadata(
        {
            "video_id": "v1",
            "split": "train",
            "theme": "baseball game",
            "tracks": [{"track_id": "person-1", "boxes": [[0.1, 0.2, 0.3, 0.4]]}],
        }
    )
    with pytest.raises(LabelFirewallError, match="action_label"):
        assert_label_free_training_metadata(
            {"video_id": "v1", "events": [{"action_label": 4}]}
        )
    with pytest.raises(LabelFirewallError, match="sealed"):
        assert_label_free_training_metadata(
            {"video_id": "v1", "dataset_split": "validation"}
        )
    with pytest.raises(LabelFirewallError, match="groundTruthBoxes"):
        assert_label_free_training_metadata(
            {"nested": {"groundTruthBoxes": [[0, 0, 1, 1]]}}
        )
