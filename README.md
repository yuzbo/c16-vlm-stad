# C16: Theme-Conditioned Event-Set VLM for STAD

C16 is a research scaffold for **spatio-temporal action detection (STAD)**.
It studies whether a native Video-LLM can discover and localize an
unknown-size set of actor-centric events from a video, a coarse scene/theme
description, and class-agnostic person tracks—without receiving a per-action
query or the video's action-label set.

The intended endpoint is an official-STAD-compatible prediction set containing
actor identity, temporal span, spatial tube, fine-grained action semantics,
event status, confidence, and evidence. Open descriptions are auxiliary; they
do not replace class-scored STAD output.

## Status

This repository is a **pre-result public research baseline**.

- C16-A (unified event-set generation) is the proposed route.
- C16-B (anonymous discovery followed by naming and verification) is a
  mandatory matched baseline and fallback.
- C16-C (open actor-tube description) is an auxiliary output only.
- The learnable C16-A/C16-B models and matched efficacy baselines are not yet
  implemented here.
- No STAD efficacy result, trained weight, benchmark ranking, or SOTA claim is
  included.

Unit tests, schema checks, media admission, and structural checks are
infrastructure evidence only. They must not be reported as model performance.

## Included components

- null-aware event-set, interval, tube, and action-status contracts;
- a supervision firewall for target labels and sealed evaluation splits;
- a deterministic event-set-to-STAD adapter;
- a train-only, aggregate problem-existence audit;
- deterministic label-blind train/diagnostic partitioning;
- real-video media-admission and processor-native batching utilities;
- learned-event-token structural invariants; and
- fail-closed pre-run/post-run result-admission contracts.

The frozen scientific design is documented in
[`docs/methods/c16-event-set-vlm-stad-design.md`](docs/methods/c16-event-set-vlm-stad-design.md).
The current evidence boundary is summarized in
[`docs/SCIENTIFIC_STATUS.md`](docs/SCIENTIFIC_STATUS.md).

## Quick checks

```bash
python -m pip install -e ".[test]"
python -m pytest
```

The tests are CPU-only and use synthetic Python fixtures to verify software
contracts. They do not constitute synthetic-video experimental analysis or
STAD efficacy evidence.

## Data, checkpoints, and operational records

MultiSports videos and annotations, pretrained model files, trained weights,
private experiment receipts, cluster submission scripts, browser state, and
machine-specific configuration are not redistributed. Obtain datasets and
models from their official sources and follow their licenses and access terms.

## Reproducibility and claims

Any future efficacy result requires a frozen code revision and configuration,
an admitted official split/evaluator identity, matched baselines, a declared
seed and search budget, explicit execution authorization, and post-run artifact
admission. See [`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md).

## License

No software license has been granted for this snapshot. Public visibility does
not by itself grant permission to copy, modify, or redistribute the code.
