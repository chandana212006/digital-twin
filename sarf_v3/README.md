# AERO-TWIN V3 · SARF

This is the independent eight-sensor synthetic study. CAFUC2 V1 and V2 remain in `aero_twin/run` and
`aero_twin/v2`. The checkpoint [manifest](../backup/pre_sarf_v3_2026-12-05/manifest.json) covers the previous
source, models, reports, plots and NGAFID audit. Existing datasets and caches stay in their original locations.

## Reproduction

Run in the workspace root with Python 3.12 and the runtime versions pinned in
[the final package](../models/v3/final/requirements.txt).

```powershell
$env:LOKY_MAX_CPU_COUNT = '2'
$env:OPENBLAS_NUM_THREADS = '2'
python -m sarf_v3.train --smoke
python -m sarf_v3.generator --work sarf_v3/work/main
python -m sarf_v3.train
python -m sarf_v3.evaluation
python -m unittest sarf_v3.test_v3 -v
python -m sarf_v3.demo
```

Train generates the dataset if absent, learns the grouped OOF stacks, freezes the validation choice,
fits the portable package and evaluates it. The explicit generator command is optional before training.
Feature matrices, OOF probabilities and trained objects are cached under `sarf_v3/work/main`.
Use a new `--work`, `--final` and `--reports` directory for modified experiments.
Evaluation consumes the already frozen methods and reconstructs the test reports from that checkpoint.

- [Research report](../reports/v3/research_report.md)
- [Results](../reports/v3/results.md) · [Metrics](../reports/v3/metrics.json) · [Presentation](../reports/v3/presentation_summary.md)
- [Generation configuration](work/main/generation.json) · [Dataset manifest](work/main/split_manifest.csv)
- [Integration](INTEGRATION.md) · [Model card](MODEL_CARD.md) · [References](SOURCES.md)
