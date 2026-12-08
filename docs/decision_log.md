# Decision Log

Record key project, architecture, dataset, and experimental decisions here so the entire team stays aligned.

| Date | Decision | Reason | Owner |
| --- | --- | --- | --- |
| 2026-12-08 | Topic 1 chosen: Automated Defect Detection | Selected as the ELE 261 research-oriented mini project using MVTec AD as the standard benchmark dataset. | Team |
| 2026-12-08 | Dataset: MVTec AD, all 15 categories | Standard industrial anomaly detection benchmark with pixel-level ground-truth masks and many published baselines to compare against. | Team |
| 2026-12-08 | Baseline: PatchCore (WideResNet-50, layer2+3, 10% coreset) | Strong standard baseline for industrial anomaly detection; requires no training and fits comfortably within 6 GB GPU memory and project deadline. | Team |
