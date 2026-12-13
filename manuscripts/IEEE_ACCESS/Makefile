# The draft of the paper for IEEE Access. Run `make help` for the targets.

MAIN := main
PDF := build/$(MAIN).pdf
PYTHON := uv run python

.PHONY: all pdf watch figures check count clean distclean archive help

all: pdf ## Build the PDF (default)

pdf: ## Build build/main.pdf with latexmk
	latexmk $(MAIN).tex

watch: ## Rebuild the PDF on every change
	latexmk -pvc -view=none $(MAIN).tex

figures: ## Remake the figures in figures/ from the runs (needs the storage root)
	$(PYTHON) figures/make_figures.py

check: pdf ## Build and list undefined references and citations, and overfull boxes in the text
	@grep -E "undefined|Overfull|Citation" build/$(MAIN).log | grep -v "while .output is active" \
		|| echo "No undefined references or overfull boxes (the class's header box is left out)."

count: ## Count the words of the text (needs texcount)
	texcount -inc -total -sum $(MAIN).tex

clean: ## Remove LaTeX's auxiliary files, keep the PDF
	latexmk -c $(MAIN).tex

distclean: ## Remove the whole build directory
	rm -rf build

archive: pdf ## Pack the sources for submission into build/submission.zip
	rm -f build/submission.zip
	zip -r build/submission.zip $(MAIN).tex latexmkrc Makefile references.bib sections style figures -x "figures/*.py" "figures/__pycache__/*"

help: ## List the targets
	@grep -E '^[a-z]+:.*## ' $(MAKEFILE_LIST) | sed -E 's/:.*## /\t/' | expand -t 12
