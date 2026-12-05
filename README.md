# AERO-TWIN V3 delivery

- [Research report](reports/v3/research_report.md)
- [Results](reports/v3/results.md), [metrics](reports/v3/metrics.json), [comparison](reports/v3/model_comparison.csv), and [13 figures](reports/v3/figures/)
- [Portable final model](models/v3/final/) and [integration guide](sarf_v3/INTEGRATION.md)
- [Source and reproduction guide](sarf_v3/README.md), [synthetic dataset](sarf_v3/work/main/telemetry.npz), and [split manifest](sarf_v3/work/main/split_manifest.csv)
- [Historical backup](backup/pre_sarf_v3_2026-12-05/manifest.json) of the CAFUC2 V1/V2 work and NGAFID audit

Run from this folder with Python 3.12 and the dependency versions listed in the final model package.

```powershell
python -m sarf_v3.demo
python -m unittest sarf_v3.test_v3 -v
```

The delivery includes trained experiment checkpoints and cached predictions. Feature matrices can be regenerated. The original CAFUC2 and NGAFID datasets stay in their original locations.
