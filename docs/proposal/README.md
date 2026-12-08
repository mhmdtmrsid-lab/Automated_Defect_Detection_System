# Research Proposal (`docs/proposal/`)

## Local Compilation (Windows PowerShell)

`pdflatex` / `latexmk` is not currently installed on this machine. To compile locally:

1. Install MiKTeX (`winget install MiKTeX.MiKTeX`), then restart your terminal.
2. Run from `docs/proposal/`:
   ```powershell
   pdflatex proposal.tex
   bibtex proposal
   pdflatex proposal.tex
   pdflatex proposal.tex
   ```

## Overleaf Compilation

Import the GitHub repository into Overleaf (`New Project -> Import from GitHub`), set the compiler main document to `docs/proposal/proposal.tex` (with working directory `docs/proposal/`), or upload the repository preserving `docs/paper_tables/` and `outputs/figures/`.
