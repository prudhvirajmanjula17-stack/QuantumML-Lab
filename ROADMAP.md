# Development roadmap

## Phase 1 — Foundation

Read the handbook, document requirements and architecture, establish a pinned local environment and modular package structure. Acceptance requires successful imports, dependency checks and ideal/noisy simulator smoke tests.

## Phase 2 — Data and classical baselines

Implement seeded moons, circles and binary wine splits, train-only preprocessing and linear/RBF SVCs. Verify reproducibility, leakage prevention and held-out metrics with tests.

## Phase 3 — Fidelity kernels

Implement the ZZ feature map, overlap verification, QSVC, Gram persistence and KTA. Verify matrix shapes, symmetry, self-overlap and agreement with direct statevector overlaps.

## Phase 4 — Variational classifier

Implement the RealAmplitudes classifier, COBYLA training with objective history and parameter-shift probability derivatives. Verify gradients numerically and record measured accuracy and loss.

## Phase 5 — Visualization and benchmarking

Generate class-sorted heatmaps, loss curves, 30 × 30 decision maps and accuracy and inference timing tables. Verify output schemas and inspect generated plots. Use shared splits and disclose timing conditions.

## Phase 6 — Real data and projected kernels

Implement the four-component wine experiment and local Pauli expectation features with an RBF kernel. Compare against global fidelity and classical models on the same held-out set. Verify projection dimensions and reproducibility.

## Phase 7 — Noise and final validation

Run the specified Aer noise model with 2048 shots, explicitly measure self-pairs and normalize the diagonal. Verify noise configuration and normalization, inspect PSD diagnostics and compare ideal and noisy outcomes. Document limitations and rerun the complete local test suite and experiment entry point.

Each phase requires verification before proceeding. Accuracy examples in the handbook are not acceptance thresholds.

## Approved Phase 5 — projected kernels

The Phase 5 request covers projected kernels, five-model comparisons, diagnostics and the optimization plan. This updates the earlier phase numbering above. The projected kernel and its tests are complete. The full noise benchmark remains pending.

## Phase 6 — proposed optimization

Follow OPTIMIZATION_PLAN.md after approval. Use fold-local preprocessing, training-only validation and fair classical controls. Preserve historical test results. Acceptance requires reproducible candidate records, leakage tests, and outer-fold evaluation. Noise benchmarking remains a subsequent phase.

## Approved Phase 6 — scientific optimization

Completed nested training-only searches, frozen historical comparisons and fresh synthetic evaluations. The audit, protocol, results and limitations are recorded in IMPLEMENTATION_AUDIT.md and OPTIMIZATION_REPORT.md. Phase 7 remains the specified noisy Aer benchmark with measured raw diagonals, normalization and PSD diagnostics. No full noise benchmark has been run.

## Approved Phase 7 — noise and robustness

Run the handbook noise configuration with measured self-overlaps, mitigation, frozen VQC inference and projected measurements. Preserve the ideal baselines and record simulator costs. Optional reduced-scale sweeps are documented separately. Phase 8 remains subject to approval.

## Approved Phase 8 — Local research application

The local Next.js workspace and FastAPI adapter expose the verified engine and saved artifacts. Acceptance covers bounded jobs, artifact downloads, nine research pages, browser verification and preserved scientific tests. See PHASE_8_REPORT.md for evidence and limitations.

## Historical proposal for Phase 9 — Custom datasets

After approval, design a validated local CSV import workflow with explicit feature and target selection, leakage-safe preprocessing and provenance. Add resource limits, schema validation and tests for malformed files and reproducibility. Preserve existing built-in datasets and historical results. This proposal was subsequently implemented in the approved Phase 9 below.

## Approved Phase 9 — custom dataset integration

Implemented local CSV validation, training-only preprocessing, bounded five-model jobs, result visualization and downloads. Acceptance covers invalid input, leakage checks, two- and four-dimensional experiments, browser comparisons, production build and dependency verification. See [PHASE_9_REPORT.md](PHASE_9_REPORT.md). Phase 10 requires approval.
