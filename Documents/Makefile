MAIN = main

.PHONY: all clean distclean watch chapter

# Full build (pdflatex + bibtex, repeated until references converge).
# latexmk cannot see a photo that is added to figures/ for a placeholder
# (\photo only looks for it), so a new or changed file there forces a rebuild.
all:
	@if [ -f $(MAIN).pdf ] && [ -n "$$(find figures -type f -newer $(MAIN).pdf 2>/dev/null)" ]; then \
		echo "New or changed file in figures/: forcing a full rebuild"; \
		latexmk -pdf -g -interaction=nonstopmode $(MAIN).tex; \
	else \
		latexmk -pdf -interaction=nonstopmode $(MAIN).tex; \
	fi

# Rebuild automatically whenever a source file changes
watch:
	latexmk -pdf -pvc -interaction=nonstopmode $(MAIN).tex

# Build a single chapter while keeping page and reference numbering:
#   make chapter CH=chapters/04_implementation
chapter:
	@test -n "$(CH)" || (echo "Usage: make chapter CH=chapters/04_implementation" && exit 1)
	latexmk -pdf -interaction=nonstopmode -jobname=draft \
		-pretex='\includeonly{$(CH)}' -usepretex $(MAIN).tex

# Remove auxiliary files, keep the PDF
clean:
	latexmk -c
	rm -f chapters/*.aux

# Remove auxiliary files and the PDF
distclean:
	latexmk -C
	rm -f chapters/*.aux draft.pdf
