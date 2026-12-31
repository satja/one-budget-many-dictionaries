# Build the paper: make (PDF), make clean
main.pdf: main.tex sections/*.tex tables/*.tex figures/*.pdf refs.bib
	latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex

clean:
	latexmk -C main.tex

.PHONY: clean
