# Decision Log

Record key project, architecture, dataset, and experimental decisions here so the entire team stays aligned.

| Date | Decision | Reason | Owner |
| --- | --- | --- | --- |
| 2026-12-08 | Topic 1 chosen: Automated Defect Detection | Selected as the ELE 261 research-oriented mini project using MVTec AD as the standard benchmark dataset. | Team |
| 2026-12-08 | Dataset: MVTec AD, all 15 categories | Standard industrial anomaly detection benchmark with pixel-level ground-truth masks and many published baselines to compare against. | Team |
| 2026-12-08 | Baseline: PatchCore (WideResNet-50, layer2+3, 10% coreset) | Strong standard baseline for industrial anomaly detection; requires no training and fits comfortably within 6 GB GPU memory and project deadline. | Team |
| 2026-12-08 | Proposed method: CLAHE + unsharp enhancement and higher resolution on PatchCore; ablation with 4 fixed variants; no tuning on test data | Isolate the individual and combined effects of deterministic DIP contrast/edge enhancement and higher spatial resolution (384->336) against the 256->224 PatchCore baseline under identical core settings. | Team |
| 2026-12-08 | Final protocol: 3 seeds (42, 43, 44) for A, C, D; all four variants were fixed in advance; best variant is reported as found, no per-category selection. | Quantify seed-to-seed variance and statistical significance across all 15 categories; report C_highres honestly as the best overall variant. | Team |
