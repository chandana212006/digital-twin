# AERO-TWIN V2 presentation brief

**Selected · Histogram Gradient Boosting / F3** at validation macro F1 0.6263. The original 120 source flights and fitted grey-box model were reused. Selection used validation alone.

- Macro F1 **0.4861 → 0.6140**, binary F1 **0.1780 → 0.3753**.
- False starts **81.38 → 24.40/h** (70.0% reduction), event recall **50.7% → 44.8%**.
- Final sample recall **98.8% normal**, **29.4% throttle**, **46.6% thermal** (92.1% rise, 0.0% drop).
- Replay **5.57 ms/sample** over **7,003** rows with exact class parity.
- RPM and fuel flow measure mechanical operating changes and drive the grey-box prediction. Four CHT channels retain cylinder-local behavior. V1 residuals improved all three classifiers and forecasts exceeded persistence.
- Under the severe synthetic noise stress, V2 validation macro F1 was **0.2826** on the matched subset. Reused-test results are exploratory. Real fault and field noise performance remain unverified.

[Full results](results.md) · [Comparison table](model_comparison.csv) · [Metrics](metrics.json) · [Figures](figures/)
