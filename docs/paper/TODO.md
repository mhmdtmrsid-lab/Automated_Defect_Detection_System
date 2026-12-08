# IEEE Paper Draft TODO List (`docs/paper/`)

Items remaining for the team before final submission:

1. **Author Names & Affiliations:**
   - Replace `[Student 1 name]` through `[Student 5 name]` and placeholder emails in `docs/paper/paper.tex` and `docs/proposal/proposal.tex`.
2. **Verify Citations & Literature Benchmark Numbers (`VERIFY`):**
   - Cross-check every `note = {VERIFY}` entry in `docs/paper/refs.bib` and `docs/proposal/refs.bib` against official proceedings/PDFs (see checklist in `docs/references_to_verify.md`).
   - Fill the `[VERIFY]` benchmark numbers in `docs/proposal/proposal.tex` (Table `tab:lit_benchmark`) directly from the published tables of PaDiM, STFPM, PatchCore, Reverse Distillation, and EfficientAD.
   - Confirm exact target venue names in Proposal Section 7 (`[VERIFY]`).
3. **Smart Holographic Display Clarification:**
   - Confirm with **Dr. Ahmed Magdy** whether a physical or simulated Pepper's-ghost display integration is required, then update or remove the `% TODO:` subsection in `proposal.tex` and `paper.tex`.
4. **LaTeX Compilation & Visual Inspection:**
   - `pdflatex`/`IEEEtran.cls` are not installed on this local machine. Either:
     - Install MiKTeX (`winget install MiKTeX.MiKTeX`) and compile locally (`pdflatex paper.tex; bibtex paper; pdflatex paper.tex; pdflatex paper.tex`), or
     - Import the GitHub repo into Overleaf (`IEEEtran.cls` is built into Overleaf) and visually verify that all tables (`table_main_results.tex`, `table_per_category.tex`, `table_efficiency.tex`) and figures fit within IEEE two-column margins without overfull `\hbox` warnings.
5. **Optional Extensions for Publication Quality:**
   - Multi-scale feature fusion ($224 + 336$) to recover `transistor` global context while keeping `336` local PRO gains.
   - Evaluate additional backbones/methods (e.g., DINOv2, RD4AD, EfficientAD) and a second benchmark dataset (e.g., VisA).
