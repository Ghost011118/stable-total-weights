# Stable Total Weights Can Increase Gradient Error in Class-Balanced Learning

**Andrew Wang** · Research draft · [Read the paper](paper/main.pdf) · [Download v1.1](https://github.com/Ghost011118/stable-total-weights/releases/tag/v1.1) · [Reproduce the results](REPRODUCING.md)

Does keeping the sum of class weights steady make a minibatch gradient more accurate? In a two-example logistic regression problem, minimizing the variance of the weight sum reduces that variance by **90.48%** while increasing the best achievable gradient mean squared error by **12.93%**.

![Two-example comparison of weight variance and gradient error](paper/tradeoff.png)

## Evidence from image classification

We compared weighting rules at the same model parameters. Each update averaged 16 independent groups of four samples drawn with replacement. The analysis covers nonnegative rules that use only the labels in each group and match the target class distribution in expectation.

- **Exploration.** We studied two MedMNIST benchmarks with a frozen DINOv2-S encoder.
- **Transfer test.** We used a frozen MobileNetV3-Small on all 43 GTSRB classes. At each of nine checkpoints specified in the [local protocol](protocol.md), the [lower bound](bounds.csv) on gradient error for the entire minimum-total-variance family exceeded the fixed-denominator error by **18.89–19.70%**.
- **Classification.** Across ten paired seeds, one implementation changed test macro recall by **−0.084 percentage points** relative to fixed weighting. The [95% interval](paired.csv) of **[−0.242, +0.073]** includes zero. This interval measures training randomness on a fixed dataset. The gradient result alone cannot predict test accuracy.

## Check the numbers

In a fresh working copy with Python 3.12, run the following commands. They use saved outputs and require no GPU or image downloads. Some CSV tables will be regenerated.

    python -m pip install numpy==2.3.5 scipy==1.16.3
    python verify.py

The [replication guide](REPRODUCING.md) covers the independent numerical evaluation, [exploratory archive](previous/medical.zip), full CPU experiments and [LaTeX source](paper/main.tex). The transfer protocol was recorded locally without external registration.

## Version history

[Version 1.1](https://github.com/Ghost011118/stable-total-weights/releases/tag/v1.1) links directly to the [original replication archive](https://github.com/Ghost011118/stable-total-weights/releases/tag/v1.0) in Section 9.1, updates the AI disclosure and removes unused font references from the figures. The experiments, analysis code and numerical results are unchanged.

## Data and status

The experiments use [GTSRB by Stallkamp et al.](https://doi.org/10.1016/j.neunet.2012.02.016) and [MedMNIST v2 by Yang et al.](https://doi.org/10.1038/s41597-022-01721-8). The [MedMNIST terms](https://medmnist.com/) include [CC BY-NC 4.0 for DermaMNIST](https://creativecommons.org/licenses/by-nc/4.0/) and [CC BY 4.0 for OrganCMNIST](https://creativecommons.org/licenses/by/4.0/). The replication materials contain derived results and test labels. They exclude images, per-image features and pretrained encoders.

This draft awaits author review and has not undergone peer review. The paper discloses substantial AI assistance with research design, derivations, code, experiment execution, literature review and writing.
