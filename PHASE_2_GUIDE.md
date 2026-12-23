# Phase 2 explained

## What we are testing

We need classical reference models before judging a quantum classifier. Both SVMs receive exactly the same processed training and test arrays. The test labels are used only for final evaluation.

## The datasets

- **Moons** contains two noisy, interlocking half circles. It tests whether a straight boundary can follow a curved pattern.
- **Circles** contains a noisy inner ring and outer ring. A straight line generally cannot separate both rings.
- **Wine** contains chemical measurements from wine samples. We retain classes 0 and 1 and reduce 13 measurements to four components. This is a small binary benchmark and does not represent all wine varieties.

Moons and circles each contain 120 samples. Wine contains 130 selected samples. A stratified split preserves class proportions approximately. The split uses 90/30 samples for each synthetic dataset and 97/33 for wine because the test size rounds upward.

## Preparing the data

We split first with seed 42. For wine, StandardScaler uses training means and standard deviations so measurements with large units do not dominate PCA. PCA finds orthogonal directions of greatest variance in the standardized training data. Its first four components become the model inputs. PCA preserves variance, which does not guarantee preservation of class information.

MinMaxScaler maps each training feature to [0, π]. Quantum rotation angles are periodic, so a controlled input range is useful. Scaling does not guarantee distinct quantum states. We clip held-out values outside the training range to the nearest endpoint. This bounds angles and can hide differences between extreme values. Metadata records how many values were clipped. The wine PCA plots show the unscaled PCA projection, before angle clipping.

All fitted transformations use training samples only. Saved indices identify original dataset rows. The processed NPZ files preserve the exact model inputs for subsequent comparisons.

## The two SVMs

A support vector machine finds a separating boundary with a large margin while allowing penalized errors. Linear SVC uses a straight boundary in the processed feature space. RBF SVC uses similarities that decrease with squared distance, allowing a curved boundary.

Both use C=1.0. C controls the penalty for margin violations. RBF uses gamma="scale", which sets gamma from the training feature variance. All remaining scikit-learn SVC parameters use their defaults. The full parameter dictionary is saved with each run. No test-set tuning was performed.

## Reading the measurements

Accuracy is the fraction of correct predictions. Precision is the fraction of predicted class 1 samples that are truly class 1. Recall is the fraction of actual class 1 samples found. F1 is the harmonic mean of precision and recall. Undefined precision, recall and F1 are reported as zero.

The confusion matrix has true labels in rows and predicted labels in columns, ordered 0 then 1. Training accuracy uses the training partition. Test metrics use the held-out partition.

Training time measures one fit call. Inference time measures one prediction call for the whole test batch. Average time per sample divides that batch time by the number of test samples. These short, single-call timings are sensitive to system load and are not a stable latency benchmark. Data loading, plotting, and metric calculation are excluded.

## Interpreting the run

The RBF model can follow the rings and moons, while the linear model has limited geometric flexibility. A perfect score on 30 held-out examples does not establish perfect generalization. Different splits can change the result. No quantum advantage can be inferred from these classical runs.

The handbook gives illustrative accuracy values. Our results use a fixed seed and train-only preprocessing, with clipping for held-out angles. The handbook's specific wine example selects classes 0 and 1, which we follow. No hyperparameters were selected using test results.
