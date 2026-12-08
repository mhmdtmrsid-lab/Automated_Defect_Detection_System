# Paper Figure Captions

- **pro_multiseed_a_c_d.png**: Per-category PRO scores (FPR <= 0.30) across 3 random seeds (mean +/- std) for `A_baseline` (224), `C_highres` (336), and `D_proposed` (336 + CLAHE/unsharp).
- **delta_heatmap_multiseed.png**: Per-category Image AUROC, Pixel AUROC, and PRO differences relative to the 3-seed `A_baseline` mean (`B_enhance` from seed 42; `C_highres` and `D_proposed` from 3-seed means).
- **failure_cases_highres.png**: Four representative failure or regression cases of `C_highres` compared against `A_baseline` (`transistor`, `pill`, `cable`, and `capsule`) overlaid with colorblind-safe `cividis` heatmaps.

## Individual Panels in `failure_cases_highres.png`

- **transistor (`misplaced`, test idx 92, C score 1.24)**: Global structural displacement in `transistor` receives diffused activation at 336x336 because the fixed convolutional receptive field covers a smaller fraction of the component layout.
- **pill (`crack`, test idx 76, C score 1.10)**: Benign red speckles and embossed lettering on `pill` elevate normal-surface anomaly scores, masking a small defect.
- **cable (`cut_outer_insulation`, test idx 54, C score 1.57)**: Localized color/strand variation on `cable` triggers background responses that compete with the true defect region.
- **capsule (`crack`, test idx 16, C score 0.94)**: A micro-scale surface defect on `capsule` produces weak peak score separation against normal specular highlights on the shell.
