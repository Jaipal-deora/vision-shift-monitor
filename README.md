# vision-shift-monitor

Can we tell that an image classifier is getting worse without labels? A ResNet-18 trained on CIFAR-10 is tested under CIFAR-10-C corruptions, and two label-free detectors (maximum softmax confidence, and an MMD test on penultimate-layer embeddings) are compared against the true accuracy drop.

![Detector score against true accuracy drop](results/full/score_vs_accuracy_drop.png)

*Each point is one batch of 500 images. Both detector scores rise with the real accuracy drop; the confidence score levels off for large drops, while the MMD score keeps rising.*

## Why

Models in production receive data without labels, and the data changes over time, so accuracy cannot be measured directly. Monitoring then relies on signals computed from the model's own outputs and internal representations. This project measures how well two such signals track real accuracy loss when the input shift is known and controlled.

## Quick start

```bash
uv sync
uv run python scripts/train.py --tag full
uv run python scripts/download_cifar10c.py        # about 2.7 GB
uv run python scripts/extract_features.py --tag full
uv run python scripts/accuracy_by_corruption.py --tag full
uv run python scripts/run_detection.py --tag full
uv run python scripts/analyse.py --tag full
uv run pytest
```

Settings are in `configs/default.yaml`. `uv sync` installs the CPU-only build of PyTorch. The reported training and feature extraction were run on a CUDA GPU (Google Colab) with the same scripts, installing the other dependencies with `pip` and setting `PYTHONPATH=src`. Training takes about 29 minutes on that GPU (1,747 s, from `results/full/clean_accuracy.csv`).

## Method

- **Model:** ResNet-18 adapted to 32x32 inputs (3x3 first convolution, no max-pool), trained from scratch for 30 epochs on the 50,000 CIFAR-10 training images (random crop and horizontal flip; SGD with Nesterov momentum 0.9, weight decay 5e-4, one-cycle learning rate with maximum 0.1, batch size 128, seed 0).
- **Clean test accuracy:** 93.76% on the 10,000 CIFAR-10 test images.
- **Shift:** CIFAR-10-C, five corruptions (Gaussian noise, defocus blur, fog, brightness, JPEG compression) at severities 1 to 5. Every set contains the same 10,000 test images, corrupted.
- **Data pools** (clean test images): images 0 to 4,999 form the reference; 5,000 to 7,499 are used only to set alarm thresholds; 7,500 to 9,999 are used for evaluation. Corrupted batches come from the evaluation images only.
- **Batches:** an incoming batch is 500 images drawn at random without replacement. 200 batches per set. The same 200 index sets are reused for every corruption, so comparisons are paired.
- **Detectors** (both label-free; labels are used only afterwards to measure each batch's real accuracy):
  - *MSP:* reference mean maximum softmax probability minus the batch mean.
  - *MMD:* unbiased squared maximum mean discrepancy between the batch's 512-dimensional embeddings and 1,000 reference embeddings, with an RBF kernel whose bandwidth is set by the median heuristic.
- **Alarm rule:** a batch raises an alarm when its score exceeds the 95th percentile of scores on 200 clean calibration batches (target false-alarm rate 5%). Thresholds: MSP 0.0076, MMD 0.00076.
- **True accuracy drop of a batch:** reference accuracy (93.56% on the 5,000 reference images) minus the batch accuracy.

## Results

### Accuracy under corruption

Test accuracy (%) on all 10,000 images of each set (`results/full/accuracy_by_corruption.csv`). Clean: 93.76.

| Corruption | Severity 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| Gaussian noise | 77.25 | 53.61 | 33.40 | 27.05 | 22.97 |
| Defocus blur | 93.58 | 92.28 | 87.73 | 77.85 | 54.05 |
| Fog | 93.54 | 92.59 | 91.13 | 88.00 | 72.56 |
| Brightness | 93.62 | 93.26 | 92.77 | 91.91 | 89.74 |
| JPEG compression | 85.56 | 80.30 | 78.09 | 75.69 | 72.47 |

![Accuracy against severity](results/full/accuracy_vs_severity.png)

### Do the detector scores track the accuracy drop?

Correlation between each batch's detector score and its true accuracy drop (`results/full/correlations.csv`). "All" covers all 5,200 batches, including 200 clean batches; each corruption row covers its 1,000 corrupted batches.

| Subset | MSP Spearman | MSP Pearson | MMD Spearman | MMD Pearson |
|---|---|---|---|---|
| All | 0.972 | 0.877 | 0.957 | 0.951 |
| Gaussian noise | 0.749 | 0.895 | 0.969 | 0.981 |
| Defocus blur | 0.970 | 0.988 | 0.955 | 0.993 |
| Fog | 0.953 | 0.985 | 0.918 | 0.982 |
| Brightness | 0.811 | 0.826 | 0.610 | 0.674 |
| JPEG compression | 0.913 | 0.932 | 0.852 | 0.874 |

### Detection rate at a 5% false-alarm target

Percentage of batches that raised an alarm, shown as MSP / MMD (`results/full/detection_rates.csv`). On 200 fresh clean batches the measured false-alarm rate was 2.0% for both detectors.

| Corruption | Severity 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| Gaussian noise | 100 / 100 | 100 / 100 | 100 / 100 | 100 / 100 | 100 / 100 |
| Defocus blur | 2.0 / 1.5 | 29.5 / 59.0 | 100 / 100 | 100 / 100 | 100 / 100 |
| Fog | 1.0 / 2.0 | 21.0 / 67.0 | 89.5 / 100 | 100 / 100 | 100 / 100 |
| Brightness | 3.0 / 7.5 | 6.0 / 19.0 | 11.5 / 50.0 | 36.5 / 90.0 | 98.5 / 100 |
| JPEG compression | 100 / 100 | 100 / 100 | 100 / 100 | 100 / 100 | 100 / 100 |

![Detection rate against severity](results/full/detection_rate_vs_severity.png)

*The Gaussian noise line is hidden behind the JPEG line, because both are at 100% for every severity.*

### Harmful and harmless shift

Taking a batch as "harmful" if its accuracy fell by at least 5 percentage points (an arbitrary cut-off chosen for this analysis; `results/full/harmful_shift.csv`):

| Detector | Alarm rate on harmful batches (n = 2,926) | Alarm rate on shifted batches with a smaller drop (n = 2,074) |
|---|---|---|
| MSP | 100% | 32.4% |
| MMD | 100% | 51.4% |

### What the results show

- Over all batches, both scores track the accuracy drop closely (Spearman 0.97 for MSP, 0.96 for MMD). The Pearson correlations differ (0.88 and 0.95) because the MSP score levels off once the accuracy drop passes about 0.3, as the scatter plot shows, while the MMD score keeps rising.
- Within single corruptions neither detector is better throughout. MSP correlates more strongly for blur, fog, brightness and JPEG; MMD correlates far more strongly for Gaussian noise (0.97 against 0.75). Both are weakest on brightness, where accuracy changes least (93.76% clean to 89.74% at severity 5).
- Noise and JPEG compression were detected in every batch at every severity, including severity 1, where accuracy had already fallen by 16.5 and 8.2 points. For these two corruptions the detection rate cannot tell the detectors apart.
- For blur, fog and brightness at low and medium severity, MMD alarms earlier than MSP. At fog severity 2, accuracy fell by only 1.2 points, yet MMD alarmed on 67% of batches and MSP on 21%.
- The price of that sensitivity is more alarms on shifts that barely change accuracy: of the shifted batches with a drop under 5 points, MMD alarmed on 51.4% and MSP on 32.4%. Whether those count as false alarms or as early warnings depends on the application.

## Limitations

- CIFAR-10-C applies synthetic corruptions to a small, clean benchmark. Real drift in production is messier.
- One model and one training seed. There are no confidence intervals, and no repeated runs to show the spread. Differences of a few points should be treated with caution.
- The three data pools come from one test set, and the 200 batches within a pool overlap heavily (500 images drawn from pools of 2,500), so the batches are not independent. The measured false-alarm rate (2.0%, from 200 batches) is below the 5% target and is itself noisy.
- Only one batch size (500) and five of the 19 CIFAR-10-C corruptions were tested. Detector behaviour depends on batch size.
- The "harmful" cut-off of 5 points is arbitrary. Correlations pooled over all corruptions mix very different shifts, so the per-corruption rows matter as well.
- The reference, calibration and evaluation images all come from the CIFAR-10 test set. The model was not selected on them (the final epoch is used), but there is no separate validation set.
- GPU training was not made bit-for-bit deterministic, so retraining may give slightly different numbers. Exact local library versions are in `uv.lock`; the GPU run used the PyTorch preinstalled on Colab, whose version was not recorded.

## References

- Krizhevsky, A. (2009). Learning multiple layers of features from tiny images. (CIFAR-10)
- Hendrycks, D. and Dietterich, T. (2019). Benchmarking neural network robustness to common corruptions and perturbations. ICLR. (CIFAR-10-C)

## Licence

MIT
