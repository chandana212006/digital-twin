# SARF V3 presentation brief

- **Selected on validation:** M5, SARF (alarm policy). Test macro F1 **0.8868**, balanced accuracy **0.8511** and binary F1 **0.8839**.
- **Data:** 238,144 observations, 400 nominal runs and 96 independent robustness runs at one simulated second per cycle.
- **Architecture:** One global histogram booster, three subsystem forests, and grouped-OOF logistic fusion. All methods share the same partitions.
- **Specialization:** M4−M3 **+0.0216** macro F1, paired interval **[+0.0073, +0.0385]**. Residual ablation **+0.0092**.
- **Operations:** **10.69** false starts per normal simulated hour, **100.00%** event recall and **35.0 s** median delay for detected events.
- **Resilience:** Combined-shift macro F1 **0.7008**, high-noise macro F1 **0.8408**.
- **Integration:** 15.92 ms/sample end to end. Full held-out replay verified exact class agreement.
- **Limits:** Synthetic single faults. Vibration is an acceleration proxy. Real-engine diagnosis and airworthiness are unverified.

[Full results](results.md) · [Research report](research_report.md) · [Figures](figures/)
