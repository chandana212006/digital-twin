# V3 experimental results

The frozen validation choice was **M5, SARF (alarm policy)**. All headline results use 35,470 eligible held-out synthetic rows. Thresholds [0.77, 0.77, 0.84], confirmation 3 sample(s), finite release hold 3 sample(s).

| Configuration | Val macro F1 | Test macro F1 | Balanced accuracy | Binary F1 | False starts/h | Normal time under alarm | Event recall |
|---|---:|---:|---:|---:|---:|---:|---:|
| M1 · Random Forest | 0.8638 | 0.8549 | 0.8565 | 0.8668 | 111.70 | 13.37% | 100.00% |
| M2 · Histogram Gradient Boosting | 0.8673 | 0.8719 | 0.8638 | 0.8805 | 76.65 | 9.42% | 100.00% |
| M3 · Conventional stacking | 0.8495 | 0.8419 | 0.8601 | 0.8600 | 109.92 | 19.12% | 100.00% |
| M4 · SARF (argmax) | 0.8592 | 0.8635 | 0.8761 | 0.8801 | 133.29 | 14.96% | 100.00% |
| M5 · SARF (alarm policy) | 0.8863 | 0.8868 | 0.8511 | 0.8839 | 10.69 | 2.23% | 100.00% |
| A1 · SARF without residuals | 0.8491 | 0.8543 | 0.8699 | 0.8720 | 149.73 | 16.83% | 100.00% |

SARF before policy minus conventional stacking was **+0.0216** macro F1 (paired run-bootstrap 95% interval **[+0.0073, +0.0385]**).
SARF with physics minus the raw/temporal ablation was **+0.0092**. The SARF alarm policy changed false starts/h by **-122.59** and event recall by **+0.00%**.
The selected macro F1 interval was **[0.8657, 0.9043]**.

## Selected per-class performance

| Class | Precision | Recall | F1 | Average precision | Scored rows |
|---|---:|---:|---:|---:|---:|
| Normal | 0.8443 | 0.9777 | 0.9061 | 0.9633 | 18,177 |
| Overheating / thermal degradation | 0.9248 | 0.7246 | 0.8125 | 0.8986 | 5,722 |
| Lubrication degradation | 0.9943 | 0.7994 | 0.8863 | 0.9536 | 5,912 |
| Misfire-related vibration anomaly | 0.9853 | 0.9026 | 0.9422 | 0.9673 | 5,659 |

## Independent synthetic robustness

| Scenario | Macro F1 | Binary F1 | False starts/h | Event recall |
|---|---:|---:|---:|---:|
| combined | 0.7008 | 0.6695 | 24.62 | 94.44% |
| noise | 0.8408 | 0.8399 | 9.60 | 100.00% |
| nominal | 0.8709 | 0.8715 | 15.27 | 100.00% |
| weak | 0.7417 | 0.7258 | 9.95 | 88.89% |

## Detection and targets

Detected **60/60** events. Median delay **35.0 s**, p90 **86.9 s**, measured from recorded activation among detected events. Correct-category event recall was **100.00%**.

| Metric | Target | Observed | Met |
|---|---:|---:|---|
| Macro F1 | ≥ 0.85 | 0.8868 | Yes |
| Balanced accuracy | ≥ 0.85 | 0.8511 | Yes |
| Binary F1 | ≥ 0.85 | 0.8839 | Yes |
| False starts/h | ≤ 5 | 10.6948 | No |
| End-to-end ms/sample | ≤ 20 | 15.9240 | Yes |
| Overheating / thermal degradation recall | ≥ 0.8 | 0.7246 | No |
| Lubrication degradation recall | ≥ 0.8 | 0.7994 | No |
| Misfire-related vibration anomaly recall | ≥ 0.8 | 0.9026 | Yes |

## Cost and verification

All OOF, full training and fusion fits took **238.6 s** in aggregate, excluding feature extraction and reporting.
The packaged artifact is **2.35 MB**. A 502-sample held-out replay verified identical classes and a maximum probability difference of **2.22e-16**.
Replay took **15.92 ms/sample**, including feature extraction and classification.

See [research report](research_report.md), [metrics](metrics.json), [comparison CSV](model_comparison.csv), and [figures](figures/).
