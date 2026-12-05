# Aircraft-held-out transfer

Fixed architecture · Random Forest / F3. Each fold refits all coefficients and the classifier using only the original training groups from the other three types. It scores the original test flights of the excluded type. Architecture selection used all four types in the separate main validation set, so type transfer is exploratory and the test flights remain untouched.

| Excluded aircraft type | Train / test groups | Scored rows | Macro F1 | Fit (s) |
|---|---:|---:|---:|---:|
| C172R | 63 / 5 | 133,776 | 0.4664 | 40.72 |
| C172S | 63 / 5 | 169,732 | 0.5142 | 40.57 |
| SR20 | 63 / 5 | 161,656 | 0.3896 | 39.31 |
| SR20G6 | 63 / 5 | 162,376 | 0.5690 | 39.89 |
