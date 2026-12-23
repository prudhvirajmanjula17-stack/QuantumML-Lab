# Historical holdout accuracy

Original / optimized configurations. These holdouts were previously observed and are not independent validation. Values are from the frozen Phase 6 evaluation.

| Model | Moons | Circles | Wine |
| --- | ---: | ---: | ---: |
| Linear SVM | 93.3% / 93.3% | 53.3% / 50.0% | 93.9% / 93.9% |
| RBF SVM | 100.0% / 100.0% | 100.0% / 100.0% | 97.0% / 97.0% |
| Fidelity QSVC | 76.7% / 100.0% | 80.0% / 100.0% | 84.8% / 90.9% |
| VQC | 66.7% / 70.0% | 80.0% / 86.7% | 81.8% / 84.8% |
| Projected SVM | 53.3% / 100.0% | 63.3% / 96.7% | 66.7% / 87.9% |

## Combined noise, seed 42

Local Aer simulation. QSVC uses the normalized kernel. Accuracy percentages are from saved results.

| Dataset | Model | Original | Optimized |
| --- | --- | ---: | ---: |
| Moons | QSVC | 76.7% | 100.0% |
| Moons | VQC | 66.7% | 70.0% |
| Moons | PQK | 50.0% | 100.0% |
| Circles | QSVC | 80.0% | 100.0% |
| Circles | VQC | 80.0% | 86.7% |
| Circles | PQK | 60.0% | 100.0% |
| Wine | QSVC | 84.8% | 90.9% |
| Wine | VQC | 78.8% | 87.9% |
| Wine | PQK | 60.6% | 90.9% |
