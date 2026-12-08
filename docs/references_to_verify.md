# References & Benchmark Numbers to Verify (`VERIFY`)

All bibliography entries in `docs/proposal/refs.bib` and `docs/paper/refs.bib` carry `note = {VERIFY}` until a team member cross-checks the exact PDF/publisher metadata. Published benchmark numbers in the Literature Review table are also marked `[VERIFY]` so no unverified numbers are stated as fact.

---

## 1. Bibliography Entries (`refs.bib`)

| Bib Key | Authors (Verify Spelling/Order) | Year | Venue | Exact Fields to Confirm |
| --- | --- | --- | --- | --- |
| `bergmann2019mvtec` | Bergmann, Fauser, Sattlegger, Steger | 2019 | CVPR | Confirm page range (`9592--9600` vs `9584--9592` depending on CVF print/online) |
| `bergmann2021mvtec_ijcv` | Bergmann, Batzner, Fauser, Sattlegger, Steger | 2021 | IJCV | Confirm second author (`Kilian Batzner` vs CVPR 2019 author list), volume `129(4)`, pages `1038--1059` |
| `roth2022patchcore` | Roth, Pemula, Zepeda, Schölkopf, Brox, Gehler | 2022 | CVPR | Confirm page range (`14298--14308` vs `14318--14328` in CVF proceedings) |
| `defard2021padim` | Defard, Setkov, Loesch, Audigier | 2021 | ICPR Workshops | Confirm exact Springer LNCS volume/pages (`475--489`) |
| `cohen2020spade` | Cohen, Hoshen | 2020 | arXiv | Confirm `arXiv:2005.02357` and whether a peer-reviewed venue version should be cited |
| `wang2021stfpm` | Wang, Han, Ding, Huang | 2021 | BMVC | Confirm BMVC 2021 paper ID / page numbers |
| `deng2022reverse` | Deng, Li | 2022 | CVPR | Confirm exact page range (`9737--9746`) from CVF Open Access PDF |
| `batzner2024efficientad` | Batzner, Heckler, König | 2024 | WACV | Confirm exact page range (`128--138`) from CVF Open Access PDF |
| `zagoruyko2016wide` | Zagoruyko, Komodakis | 2016 | BMVC | Confirm BMVC 2016 page numbers / paper ID |
| `zuiderveld1994clahe` | Zuiderveld | 1994 | Graphics Gems IV | Confirm editor (`Paul S. Heckbert`), publisher (`Academic Press`), pages (`474--485`) |

---

## 2. Literature Review Benchmark Numbers (`[VERIFY]` Table Placeholders)

Fill these `[VERIFY]` cells directly from the original papers (do not copy from third-party blogs):

| Method | Citation | Image AUROC (%) | Pixel AUROC (%) | PRO (%) | Exact Paper Source Table to Check |
| --- | --- | --- | --- | --- | --- |
| PaDiM (WRN-50) | `defard2021padim` | `[VERIFY]` | `[VERIFY]` | `[VERIFY]` | Defard et al. (ICPRW 2021), Table 1 & Table 2 (MVTec AD average across 15 categories) |
| STFPM | `wang2021stfpm` | `[VERIFY]` | `[VERIFY]` | `[VERIFY]` | Wang et al. (BMVC 2021), Table 1 / Table 2 (MVTec AD average) |
| PatchCore (10% / WRN-50) | `roth2022patchcore` | `[VERIFY]` | `[VERIFY]` | `[VERIFY]` | Roth et al. (CVPR 2022), Table 1 & Table 2 (PatchCore-10% / 25% on MVTec AD) |
| Reverse Distillation (RD4AD) | `deng2022reverse` | `[VERIFY]` | `[VERIFY]` | `[VERIFY]` | Deng & Li (CVPR 2022), Table 1 & Table 2 (MVTec AD image/pixel/PRO averages) |
| EfficientAD-S / M | `batzner2024efficientad` | `[VERIFY]` | `[VERIFY]` | `[VERIFY]` | Batzner et al. (WACV 2024), Table 1 & Table 2 (MVTec AD AUROC & PRO) |

*(Note: Our own reproduced PatchCore baseline numbers in both documents are real and taken directly from `outputs/results/multiseed_summary.csv`.)*

---

## 3. Suggested Publication Venues (`[VERIFY]` in Proposal Section 7)

Confirm submission deadlines, scope, and exact CFP names before targeting:
- `[VERIFY]` Workshops at **CVPR / ICCV / WACV** focused on Visual Anomaly and Novelty Detection (e.g., *VAND* / Industrial Anomaly Detection workshops).
- `[VERIFY]` **IEEE** journals/conferences on industrial inspection & automation (e.g., *IEEE Transactions on Industrial Informatics*, *IEEE Access*, *IEEE International Conference on Image Processing (ICIP)*).
- `[VERIFY]` **Elsevier** journals on industrial vision & inspection (e.g., *Computers in Industry*, *Engineering Applications of Artificial Intelligence*, *Pattern Recognition Letters*).
