# The draft for IEEE Access

The paper drawn from reports 023 to 030: closed-loop neural attractors learned from
demonstration. Everything the PDF needs is in this directory; `make` builds it into
`build/main.pdf`, and `make help` lists the other targets.

- `main.tex`: the front matter of the IEEE Access template, and the sections in order.
- `sections/`: one file for each section, the abstract, and the keywords.
- `figures/`: the figures as PDF, and `make_figures.py`, which makes them from the runs in
  the storage root and the reports' copies (`make figures`). Building the PDF needs only
  the PDF files.
- `references.bib`: the references, in IEEEtran's BibTeX style.
- `style/`: the template's class, BibTeX style, fonts, and logos, as downloaded
  (`template/ACCESS_latex_template_20260513.zip`).
- `latexmkrc`: pdfLaTeX and BibTeX, everything into `build/`, `style/` on the search paths.

The template's own sample, `access.tex`, is left in the zip. Its class does not load TikZ,
so diagrams are drawn as PDF figures.
