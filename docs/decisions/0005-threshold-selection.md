# ADR-0005: Thresholds from the precision/recall trade-off

Status: accepted

## Context
A single 0.5 cut-off hides the cost asymmetry: missing a flagged creative is worse than sending a clean one to a human, but auto-rejecting a clean one costs an advertiser.

## Decision
Two thresholds chosen on the VALIDATION split only: review = highest t with recall >= 0.95 (everything at/above goes to a human or worse); reject = lowest t with precision >= 0.99 (auto-reject only when nearly certain). Between them is the manual-review band. Test-split confusion matrices at both thresholds are reported in README and `benchmarks/eval.md`. Policies may override per advertiser/placement.

## Consequences
Targets (0.95 / 0.99) are a stated business choice, not derived. The review band size is the human-cost knob; widening it trades reviewer load for fewer FNs. Thresholds are tied to one model version and must be re-picked after retraining.
