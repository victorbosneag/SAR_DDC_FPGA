# Build the lab report. Requires latexmk and a TeX Live installation.
#   make        build main.pdf
#   make watch  rebuild on file changes
#   make clean  remove auxiliary files
#   make distclean  also remove main.pdf

MAIN := main
LATEXMK := latexmk
FLAGS := -pdf -interaction=nonstopmode -halt-on-error -outdir=build

SRC := $(MAIN).tex $(wildcard sections/*.tex) $(wildcard figures/*)

.PHONY: all watch clean distclean

all: $(MAIN).pdf

$(MAIN).pdf: $(SRC)
	$(LATEXMK) $(FLAGS) $(MAIN).tex
	cp build/$(MAIN).pdf $(MAIN).pdf

watch:
	$(LATEXMK) $(FLAGS) -pvc $(MAIN).tex

clean:
	$(LATEXMK) -C -outdir=build
	rm -rf build

distclean: clean
	rm -f $(MAIN).pdf
