# ELE 261 Deliverables — Conversion and Completion Guide

This folder contains the written content for the course deliverables. It does **not** yet contain final submission-ready PDF/PPTX files. Convert only after the placeholders below are completed and the team confirms the final format, deadline, and demo/threshold details.

## Files in this folder

| File | Purpose | Final output still needed |
|---|---|---|
| `research_proposal.md` | Prospective research proposal consistent with the completed benchmark design | PDF |
| `final_paper.md` | IEEE-style final paper content with exact repository numbers and figure placeholders | IEEE or Springer PDF |
| `presentation_slides.md` | 14 main slides plus 2 appendix slides, with speaker notes | PPTX / Google Slides / PDF |
| `references.bib` | Verified BibTeX references | Render into proposal/paper reference lists |
| `README.md` | This conversion/completion guide | No submission output |

## Placeholders Mohamed/team must supply

Search all files in this folder for `[` and replace every bracketed placeholder before conversion.

### Required team information

- Team names and author order are confirmed: Mohamed Tamer Saied; Mohamed Hamed Mostafa Khater; Ahmed Mohamed Ahmed Mohamed Ahmed; Abd Wahab Reda Sayed; Mohamed Hani Monir Ali.
- Team roles are assigned: Mohamed Tamer Saied — baseline PatchCore implementation and comparisons/benchmarking; Mohamed Hamed Mostafa Khater — dataset preparation, EDA, and preprocessing; Ahmed Mohamed Ahmed Mohamed Ahmed — evaluation, visualization, error analysis, and presentation slides; Abd Wahab Reda Sayed — system integration and Smart Holographic layer; Mohamed Hani Monir Ali — literature review and research paper writing.
- Student IDs for all five members, if required by the course template.
- Emails, section/group number, and corresponding author, if required.
- Whether Dr. Ahmed Magdy should appear only as lecturer/supervisor or also in an acknowledgment; confirm acknowledgment wording.

### Required course/submission decisions

- Confirm deadline: the brief shows **11-12-2026**. Confirm whether that was the proposal deadline, final deadline, an extended deadline, or a date-format issue.
- Confirm final paper format: **IEEE** or **Springer**.
- Confirm page limit, slide limit, presentation duration, file-naming rules, and whether a university template/logo is required.
- Confirm whether proposal/paper/slides already exist elsewhere and must be merged with these drafts.
- Add repository URL, release tag, or commit hash for code/data availability.
- Confirm whether the holographic-style demo screenshot/video is ready to insert.
- Confirm the demo threshold/decision rule. Do not select a threshold using defective test labels; use held-out normal data or state the rule as a demonstration-only operating point.
- Confirm whether any team member wants a different title wording. The current title adds “Visualization” after “Smart Holographic” to avoid claiming hardware that was not built.

## How to convert to PDF

### Option A — Pandoc with citations

Install Pandoc and a LaTeX engine, then render citations from `references.bib`. Example commands from the repository root:

```bash
pandoc docs/deliverables/research_proposal.md \
  --citeproc --bibliography=docs/deliverables/references.bib \
  -o research_proposal.pdf

pandoc docs/deliverables/final_paper.md \
  --citeproc --bibliography=docs/deliverables/references.bib \
  -o final_paper.pdf
```

Before using these commands for submission:

1. Replace placeholders.
2. Insert the referenced figures at the figure-placeholder locations.
3. Apply the required IEEE/Springer template instead of Pandoc's default layout.
4. Check table widths, figure captions, equation/code-block formatting, and page count.
5. Verify every citation rendered and no `[@...]` keys remain.

### Option B — LaTeX template

For an IEEE submission, copy the paper text into the official IEEE conference/journal template, convert Markdown tables to LaTeX tables, insert figures from `outputs/figures/`, and use `references.bib` with BibTeX/BibLaTeX. For Springer, use the current Springer template and reference style required by the chosen venue/course instruction.

Do not submit the Markdown file itself as the “IEEE/Springer paper” unless Dr. Ahmed Magdy explicitly accepts Markdown.

## How to convert slides to PPTX

`presentation_slides.md` is structured as slide-by-slide content with speaker notes. It is not a finished deck.

Recommended conversion:

1. Create a 16:9 deck using the university/course template if one exists.
2. Create one slide per `## Slide N` section.
3. Paste only “On-slide content” onto the slide.
4. Paste “Speaker notes” into presenter notes.
5. Insert the listed figure files; crop consistently and keep heatmap/ground-truth alignment visible.
6. Add the holographic-style demo screenshot/video to Slide 8 when available.
7. Verify the confirmed team names on Slides 1 and 14.
8. Keep appendix slides after the conclusion for questions.
9. Export a PDF backup in addition to PPTX.

Suggested visual files already in the repository:

- `outputs/figures/sample_grid.png`
- `outputs/figures/class_balance.png`
- `outputs/figures/ablation/enhancement_before_after.png`
- `outputs/figures/ablation/qualitative_a_vs_d.png`
- `outputs/figures/paper/pro_multiseed_a_c_d.png`
- `outputs/figures/paper/delta_heatmap_multiseed.png`
- `outputs/figures/paper/failure_cases_highres.png`

## Numbers and their repository sources

Every project-specific number in the proposal/paper/slides should remain traceable to these sources. If code or results are rerun, update all three documents together.

| Claim/number | Repository source |
|---|---|
| Dataset counts: 3,629 train; 467 good test; 1,258 defective test; 5,354 total; 73 defect types | `outputs/results/dataset_stats.csv` summed across 15 categories |
| Mean defect-area examples: screw 0.335%, metal_nut 14.489% | `outputs/results/dataset_stats.csv` |
| CLAHE clip 2.0, tile 8 × 8; unsharp sigma 1.0, amount 0.5 | `configs/config.yaml` |
| WideResNet-50 layer2/layer3, 1024-D embedding, 10% coreset, projection 128, chunk 2048, Gaussian sigma 4.0, PRO FPR limit 0.30 | `configs/config.yaml` |
| A/C/D three-seed aggregate metrics and object/texture scopes | `outputs/results/multiseed_summary.csv` |
| B single-seed metrics | `outputs/results/ablation_all.csv` and `docs/error_analysis.md` |
| Wilcoxon p-values, improved/degraded/tied counts, mean/median deltas | `outputs/results/statistical_tests.csv` |
| Per-category gains/regressions and interpretation | `docs/error_analysis.md` |
| Hardware, Python version, expected runtimes, reproduction commands | `docs/reproducibility.md` |
| Failure-case figure contents | `docs/figure_captions.md` |

## Scientific wording that must not be changed casually

- **C_highres is best overall.** Do not rewrite the conclusion to claim D_proposed is best.
- **D_proposed beats A_baseline**, especially on PRO, but **does not beat C_highres**.
- **B_enhance alone hurts** relative to A in the recorded single-seed check.
- Published literature numbers are context under different protocols, not direct evidence that this implementation beats prior work.
- The “Smart Holographic” component is a **holographic-style visualization/inspection layer**, not true volumetric holographic hardware.
- B_enhance is seed 42 only and must stay labeled as single-seed.
- Efficiency numbers are recorded pipeline timings, not clean deployment latency.

## Reference verification note

`references.bib` contains MVTec AD, SPADE, PaDiM, STFPM, PatchCore, RD4AD, Wide Residual Networks, CLAHE/adaptive histogram equalization, and unsharp-masking sources. DOI/arXiv details were checked against publisher/arXiv records during drafting. If the team adds references, verify each DOI/venue/page range from the publisher, DOI resolver, arXiv, or conference proceedings before adding it. Do not invent DOIs.

## Final checklist before submission

- [ ] All bracketed placeholders replaced.
- [x] Team names/author order confirmed.
- [x] Team roles assigned and recorded in the proposal, paper, slides, and `docs/team_roles.md`.
- [ ] Team student IDs confirmed, if required.
- [ ] Deadline and IEEE-vs-Springer format confirmed.
- [ ] Figures inserted with captions and readable labels.
- [ ] Holographic-style demo screenshot/video inserted or explicitly marked as future/demo-only.
- [ ] Threshold/decision rule documented honestly.
- [ ] Proposal PDF generated and visually checked.
- [ ] Final paper PDF generated in required template and visually checked.
- [ ] Slides PPTX generated with speaker notes and PDF backup.
- [ ] Code/documentation/reproducibility notes included in submission package.
- [ ] Dataset license attribution retained; dataset itself not redistributed unless license/course rules allow it.
- [ ] Repository URL/commit hash added.
- [ ] No claim that D_proposed beats C_highres.
- [ ] No claim of true holographic hardware.
