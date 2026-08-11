# Reproducibility and result admission

## Local verification

Install the package and CPU test dependencies, then run:

```bash
python -m pip install -e ".[test]"
python -m pytest
```

These checks verify software contracts only.

## Efficacy-run prerequisites

Before any run can be treated as STAD efficacy evidence, its record must bind:

1. the exact code revision and immutable configuration;
2. dataset, split, class-map, and official evaluator identities;
3. model, processor, checkpoint, and upstream track identities;
4. the supervision ledger and leakage-firewall report;
5. matched baseline configurations and equalized comparison budgets;
6. seeds, search budget, compute ceiling, and stop rule;
7. explicit execution authorization; and
8. declared prediction, log, and normalized-result destinations.

After execution, full-split completion, per-seed artifacts, raw evaluator logs,
hashes, local reproduction, and an independent integrity audit are required
before a result can be admitted for a paper claim.

## Evidence classes

- `infrastructure_evidence`: software, data-identity, decode, schema, and
  evaluator sanity checks; never model performance.
- `pilot_diagnostic`: a preregistered diagnostic used for falsification or
  debugging; never promoted to an official benchmark result.
- `official_main_result`: a complete, protocol-matched result admitted after
  both pre-run and post-run checks.
- `secondary_non_comparable`: useful analysis whose protocol differs from the
  official comparison and must remain separate.

The code in `src/c16_stad/result_admission.py` and the accompanying JSON Schema
implement a fail-closed subset of this policy. Presence of the validator does
not imply that any run has passed it.
