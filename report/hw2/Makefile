.PHONY: all clean
LATEXMK ?= latexmk

all:
	$(LATEXMK) -pdf -jobname=report -interaction=nonstopmode -halt-on-error main.tex

clean:
	$(LATEXMK) -c -jobname=report main.tex
