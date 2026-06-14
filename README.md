# GLSAPP

MATLAB reference implementation of **Global-local spatially aware
preserving projection (GLSAPP)** for hyperspectral image dimensionality
reduction.

GLSAPP constructs a supervised signed graph from spectral and spatial
neighborhoods. Same-class nearby samples are attracted, while
different-class distant samples are repelled. A generalized eigenvalue
problem then learns a linear low-dimensional projection.

## Framework

![Overview of the GLSAPP framework](assets/GLSAPP_framework.png)

The framework jointly constructs spectral and spatial nearest-neighbor
graphs for local attraction, together with spectral and spatial
farthest-neighbor graphs for global repulsion.

## Paper

T. Zhang, F. Wang, and L. Zeng, "Global-local spatially aware preserving
projection for dimensionality reduction of hyperspectral images,"
*Infrared Physics & Technology*, vol. 150, article 106014, 2025.

https://doi.org/10.1016/j.infrared.2025.106014

Please cite the paper and this repository when using the code.

## Repository structure

```text
GLSAPP/
|-- demo_GLSAPP_IndianPines.m
|-- src/
|   |-- glsapp.m
|   |-- construct_glsapp_graph.m
|   |-- transform_glsapp.m
|   |-- stratified_split.m
|   |-- minmax_normalize.m
|   |-- one_nn_predict.m
|   `-- classification_metrics.m
|-- tests/
|   `-- run_tests.m
`-- data/
    `-- README.md
```

## Requirements

- MATLAB R2021a or later
- No additional MATLAB toolboxes are required

The implementation uses dense pairwise distance matrices and therefore
requires O(n^2) memory for n training samples.

## Quick start

1. Download `Indian_pines_corrected.mat` and `Indian_pines_gt.mat`.
2. Place both files in `data/`.
3. From MATLAB, run:

```matlab
results = demo_GLSAPP_IndianPines;
```

The demo follows the paper's Indian Pines setup:

- 10% training samples with at least 10 samples per class
- 10 randomized trials
- `k = 9`
- `beta = 1`
- 20 retained dimensions
- one-nearest-neighbor classification

The function prints per-trial OA, AA, and kappa, reports mean and standard
deviation, and displays the classification map from the best trial.

The paper reports 82.54% OA, 84.78% AA, and 80.06% kappa for Indian
Pines. A validation run of this repository produced 83.16 +/- 0.76% OA,
84.93 +/- 1.23% AA, and 80.74 +/- 0.86% kappa. Exact values depend on
the randomized split and MATLAB numerical routines.

To use dataset files stored elsewhere:

```matlab
results = demo_GLSAPP_IndianPines("D:\datasets\IndianPines");
```

## Core API

```matlab
options = struct( ...
    "NumNeighbors", 9, ...
    "Beta", 1, ...
    "NumDimensions", 20, ...
    "Regularization", 1e-8, ...
    "DistanceScale", "paper");

model = glsapp(XTrain, yTrain, trainCoordinates, options);
ZTrain = transform_glsapp(model, XTrain);
ZTest = transform_glsapp(model, XTest);
```

Inputs use samples in rows:

- `XTrain`: `nTrain`-by-`nBands` spectral matrix
- `yTrain`: `nTrain`-by-1 positive integer labels
- `trainCoordinates`: `nTrain`-by-2 image row/column coordinates

## Reproducibility notes

- Random splits use fixed trial seeds.
- Feature scaling is performed once on all labeled pixels, matching the
  supplied experimental code.
- `DistanceScale="paper"` uses the squared-distance Gaussian kernels and
  common mean spectral bandwidth described in the paper.
- `DistanceScale="std"` matches the supplied experimental script, which
  uses unsquared distances and separate standard-deviation bandwidths.
- The supplied script also uses 5% training data, five trials, and
  `beta=0.01`; these differ from the settings reported in the paper.
- The signed graph is symmetrized with the max rule used implicitly by
  the original LPP solver.
- Dataset files and generated results are excluded from version control.

## Tests

```matlab
addpath("tests");
run_tests;
```

## Questions and feedback

For questions about the method, implementation, or experimental
reproduction, please contact Tao Zhang at
[lookaround.zhang@foxmail.com](mailto:lookaround.zhang@foxmail.com).

Bug reports, reproduction discrepancies, and suggestions for improvement
are welcome. Please open a GitHub issue or contact us by email.

## License

This project is released under the MIT License. See `LICENSE`.
