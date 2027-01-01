# Reproducing the results

## Offline checks

Unpack into a fresh directory. Use Python 3.12 without -O. For the transfer verification, only NumPy 2.3.5 and SciPy 1.16.3 are needed. Run from the archive root. Use a working copy since commands regenerate some CSV files.

    python verify.py

This reconstructs per-seed accuracy and macro recall from saved labels and predictions, reproduces the overlap sensitivity and intervals, and checks 17 distinct gradient comparisons. It enumerates count vectors by aggregated class counts, uses a convex hull for the total, and eliminates one variable per eligible support to evaluate the bound at the stored multipliers. The primary computation uses eligible slots, a slope stack, matrix inverses and a pseudoinverse. Both rely on the saved moments. To recalculate the multipliers and the implementation MSE, also run the following sequence.

    python bound.py
    python verify.py

For the exploratory studies, extract the archive in a separate directory. Run these commands from the repository root.

    python -m zipfile -e previous/medical.zip medical
    cd medical
    python verify.py
    python frontier_check.py
    python verify.py
    cd ..

See the extracted README.md for the full image-based workflow and dataset attribution. The archive includes the 144 small-instance checks in Appendix A. It omits the original images and pretrained weights.

## Transfer study from the public inputs

The original run used Windows with Python 3.12.14. See versions.json for the exact build strings. The original installation had a CUDA-enabled PyTorch build but all calculations used the CPU. Install compatible CPU wheels for the platform. The command below lists the relevant versions. Platform and BLAS differences can affect last digits and tied predictions.

    python -m pip install numpy==2.3.5 scipy==1.16.3 torch==2.9.1 torchvision==0.24.1 pyarrow==19.0.1 pillow==13.0.0
    python fetch.py
    python encode.py
    python core.py
    python bound.py
    python audit.py
    python verify.py

The pinned [GTSRB mirror](https://huggingface.co/datasets/bazyl/GTSRB/tree/a8093a9c7757b59d64702f892002542e8f3a1fb0) and [TorchVision MobileNetV3-Small weights](https://download.pytorch.org/models/mobilenet_v3_small-047dcff4.pth) are downloaded into raw. If network access is unavailable, populate raw/train.parquet, raw/test.parquet and raw/net.pth with the files named in fetch.py. SHA-256 values are in inputs.csv. encode.py verifies the full checkpoint digest, uses weights-only loading, and applies the preprocessing specified in the protocol. It can also be run separately for train and test by passing one split name. CPU feature extraction uses four PyTorch threads. audit.py checks exact train/test RGB intersections, replays the first seed with autograd and recomputes gradient moments by explicit per-example centering at two checkpoints. The single-seed replay shares the stored features.

## Data dictionary

- balance.npz contains training counts n, class slopes s and log scaling factors c. rules.csv reports exact label-only quantities for four samples. minvar4 assigns each eligible occurrence a weight proportional to exp(c), rescaled to the maximum slope in that group. fixed divides the target-to-sampling probability ratio by four. local4 normalizes that ratio within the group. global64 normalizes over all 64. For the three four-sample rules, average 16 independent contributions.
- scores.csv stores fractions. summary.csv contains percentages and paired.csv contains differences in percentage points. predictions.npz holds test labels and the predictions for every method and seed. overlap.csv contains zero-based row indices and pixel hashes. No patient identifiers are used.
- checkpoints.npz holds the linear heads. moments.npz stores each class-mean gradient Gram matrix G and the vector v of mean squared deviations. duals.npz gives multipliers used for the lower bound. bounds.csv records both the bound and the measured estimator MSE, each for a 64-sample update, and independent.csv reports the alternate evaluation. A negative min_signed is permitted only inside the relaxation.
- The transfer protocol was frozen locally before any new classifier runs. The replication archive includes SHA256.txt for checking files before running the scripts.

## Typesetting

Run from the paper directory with Tectonic 0.17 or a compatible LaTeX setup.

    tectonic -X compile main.tex

The archived figures can optionally be rebuilt by running python figures.py from the archive root with ReportLab 4.4.9 installed. It reads the two sets of results including previous/medical.zip. The small TeX bundle already contains these figures.
