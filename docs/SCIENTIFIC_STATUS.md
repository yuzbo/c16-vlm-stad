# Scientific status

## Task boundary

C16 targets spatio-temporal action detection (STAD), not temporal-only action
detection, clip classification, or free-form video question answering. The
planned primary output is a set of class-scored actor tubes compatible with an
official STAD evaluator.

## Frozen research question

The project asks whether a Video-LLM can discover and jointly ground an
unknown-size set of actor-centric events from `video + coarse theme`, without
being given a per-action query or the video's action-label set.

The frozen route distinguishes:

- **C16-A:** unified, null-aware event-set generation;
- **C16-B:** anonymous event discovery followed by semantic naming and
  verification, used as a mandatory matched baseline and fallback; and
- **C16-C:** open actor-tube descriptions, used only as an auxiliary output.

## Evidence state

The repository contains contracts and infrastructure, not a completed model.
There are no admitted STAD efficacy results. In particular, the following are
not performance evidence:

- unit or schema tests;
- structural event-token checks;
- dataset-property diagnostics;
- media decode/admission checks; or
- unadmitted subset, proxy, or upstream numbers.

The learnable C16-A and C16-B implementations, matched comparison protocol,
and full official evaluation remain incomplete. All proposed mechanism claims
therefore remain hypotheses to be falsified.

## Claim boundary

This snapshot may support statements about implemented contracts and
fail-closed safeguards. It cannot support claims of learnability, AP gains,
route superiority, official comparability, or state-of-the-art performance.
