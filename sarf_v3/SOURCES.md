# V3 technical sources

| Claim | Source and applicability |
|---|---|
| Baseline generator, sensor semantics and fault profiles | [RavenClaw generator, commit 31591e029f5c18ab3573e1df8999d743851b88e6](https://github.com/Vijayramanan12/SIH-RavenClaw/blob/31591e029f5c18ab3573e1df8999d743851b88e6/data/engine_data_generator.py). Vendored as `vendor/ravenclaw.py`. Generator blob `4d96635a1257ce4af50449a6908921c7bdd7166e`. |
| Licence | [Pinned licence](https://github.com/Vijayramanan12/SIH-RavenClaw/blob/31591e029f5c18ab3573e1df8999d743851b88e6/LICENSE), MIT, Copyright (c) 2026 SIH26054 Team. [Notice](vendor/LICENSE) is retained. |
| Upstream dataset and reference implementation | [Mission-labelled dataset](https://github.com/Vijayramanan12/SIH-RavenClaw/blob/main/data/engine_telemetry_dataset.csv), [classifier](https://github.com/Vijayramanan12/SIH-RavenClaw/blob/main/ml-models/src/fault_classifier.py) and [feature extractor](https://github.com/Vijayramanan12/SIH-RavenClaw/blob/main/ml-models/src/features.py). The dataset was not used for fitting and the classifier/feature code was not copied. |
| Rotax context | [Rotax 912 ULS/S product information](https://www.flyrotax.com/products/912-uls-s) gives 5,500 rev/min at maximum continuous power and 5,800 rev/min at maximum power. The simulated rpm values are informed by these scales, with no claim that all simulated sensors represent a specific validated variant. The [manual library](https://www.flyrotax.com/p/service/technical-documentation) lists applicable variant documents. No operating or airworthiness limit is asserted from an unspecified revision. |
| Physics-informed temperature | The approximate lumped energy balance motivates first-order thermal response. V3 uses measured operating controls and fitted effective coefficients. The upstream lag and temperature equations are simulation references. |
| Classifiers | [Breiman, Random Forests](https://doi.org/10.1023/A:1010933404324), [Friedman, Greedy Function Approximation](https://doi.org/10.1214/aos/1013203451) and [scikit-learn ensemble guide](https://scikit-learn.org/stable/modules/ensemble.html). |
| Learned stacking | [Wolpert, Stacked Generalization](https://doi.org/10.1016/S0893-6080(05)80023-1). V3 uses seven grouped OOF scores in SARF and eight in conventional stacking. |
| Leakage prevention and operating policy | [Grouped validation](https://scikit-learn.org/stable/modules/cross_validation.html), [decision threshold tuning](https://scikit-learn.org/stable/modules/classification_threshold.html). |
| Historical studies | [NGAFID](https://arxiv.org/abs/2210.07317), [CAFUC2](https://doi.org/10.1038/s41597-026-07733-y), [preserved local work](../backup/pre_sarf_v3_2026-12-05/manifest.json). |
| Simulation context | [Saxena et al., Turbofan Engine Degradation Simulation](https://doi.org/10.1109/PHM.2008.4711414) contextualizes simulated progression trajectories. Its turbofan model is not a basis for V3 numerical piston-engine claims. |

Upstream functional relations use a clipped RPM fraction to define ambient-dependent CHT and
RPM-dependent EGT, pressure, oil temperature, vibration magnitude and manifold pressure.
Injected temperature, oil and vibration changes are described in the research report.
V3 adds independent run seeds, timing and operating variation, corrected sample labels, a severity
scale and independent stress cohorts. Cold/warm starts, extra lag, statistical noise and parameter
offsets are transparent simulation assumptions. Neither the upstream source nor V3 establishes
RMS vibration semantics or validates actual misfire.
