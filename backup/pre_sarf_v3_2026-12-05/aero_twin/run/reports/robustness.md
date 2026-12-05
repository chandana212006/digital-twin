# Synthetic stress checks

4 source flights, one per aircraft, selected by median normal flight length (ties by ID). All variants used. 117,143/118,216 shared eligible samples. These are modified held-out experiments.

| Scenario | Macro F1 | Eligible rows before common mask |
|---|---:|---:|
| Official matched subset | 0.4710 | 117,736 |
| Added noise | 0.0138 | 117,736 |
| Missing sensors | 0.4612 | 117,143 |
| Half-strength labelled deviation | 0.4463 | 117,736 |

Noise is independent Gaussian with SD 20 rpm, 0.10 US gal/h and 0.5 °F per cylinder. Missingness removes 1% of values independently and adds a 12-second CHT1 outage per variant. Half-strength uses 50% of each matched deviation within labelled rows, preserving original event times. The matched subset is recomputed on the same eligible rows as all perturbations.
