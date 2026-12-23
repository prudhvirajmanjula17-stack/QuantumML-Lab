# Phase 6 implementation audit

The audit ran before search, using the original training partitions only. Numeric evidence is in [training_audit.json](results/phase6-seed-42/training_audit.json). Additional post-search training diagnostics are in [training_separability.json](results/phase6-seed-42/training_separability.json).

## Encoding and data

The original ZZ map uses two repetitions of Hadamards followed by single-qubit phases and adjacent pair phase operations. The phase angles are 2xᵢ and 2(π−xᵢ)(π−xⱼ). The pair operation applies its phase to odd computational-basis parity. An independent dense calculation matched Qiskit to within 3 × 10⁻¹⁵ infidelity on the audited examples. Feature parameters are bound in Qiskit parameter order. Qubit 0 is the least significant basis bit and the rightmost Pauli-string character.

Original preprocessing fits scaling on training rows, with StandardScaler and four-component PCA before angle scaling for Wine. The angle scaler clips held-out values to [0, π]. The search reconstructs raw training rows from the saved IDs and fits a fresh preprocessing pipeline within each fold. It never uses the globally fitted transformed snapshot for validation.

## Kernels and SVMs

Direct statevector fidelity uses squared absolute inner products. The saved Phase 3 compute–uncompute check and the independent audit agree with this definition. The Phase 5 local Pauli projections matched a separate amplitude implementation within 5 × 10⁻¹⁶. The training Gram matrices use symmetric pairwise kernels and the cross matrix has validation rows and training columns. The original SVMs use C=1. The projected baseline uses gamma 1/d, while the new median rule uses positive squared training-pair distances.

For the original Wine projection, the mean within-class and between-class local distances were 1.868 and 1.868. The class-centroid separation divided by within-class RMS distance fell from 1.386 in angle space to 0.215 in local Pauli space. This is evidence of weak separation in this representation. Local expectations discard joint correlations and the RBF bandwidth also matters.

The audit examined the most distant quarter of training pairs in angle space. No cross-class pair in that subset had fidelity above 0.95 for any of the three original datasets. Exact far-pair collisions are therefore unsubstantiated by this check. Changing bandwidth nevertheless changes phase wrapping and pair geometry. Training-only bandwidth sweeps show substantial changes in alignment.

## VQC

The original RealAmplitudes rotations use explicit even/odd bit-count parity. Cross-entropy is base 2 with a 10⁻¹⁰ probability floor. The compiled batch simulator executes the Qiskit ansatz rotation and CX gates, and tests compare it directly with Qiskit statevectors for both ansatz families. Each rotation parameter appears once. Shift probabilities by ±π/2, then apply the cross-entropy chain rule, including zero derivative below the floor. Finite differences agreed within 5 × 10⁻¹⁰ in the initial audit.

COBYLA is derivative-free. Objective calls, gradient calls and reported iterations are recorded separately. The original synthetic runs had different weights but training probability differences below 0.0001. The matching probabilities on observed rows support similar learned functions. Periodic parameterizations can contribute to equivalent predictions. These checks do not establish a unique optimum or a barren plateau.

## Corrections and qualifications

No defect was found in the historical scientific calculations tested here. During Phase 6 development, the independent ZZ audit initially used a bit-product phase for the pair gate. The audit was corrected to use XOR parity before the search. A pandas column-name collision in plotting was fixed after evaluation, and figures were regenerated from saved predictions. The search's progress estimate omitted 45 outer baseline refits and included 15 nonexistent full-training refits, underestimating the final count by 30. Its accounting formula is now corrected. The original code is preserved with its verified hash in the run's search_code_snapshot directory. These changes did not alter model selection or scores.
