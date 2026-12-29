TECTONIC ?= tectonic
PYTHON ?= python3
.PHONY: all pdf supplement offline view overleaf
all: pdf supplement
pdf:
	mkdir -p build
	"$(TECTONIC)" $(FLAGS) --synctex --keep-logs -o build main.tex
supplement:
	cd supplement && "$(TECTONIC)" $(FLAGS) supplement.tex
offline: FLAGS = --only-cached
offline: all
view: pdf
	open build/main.pdf
overleaf:
	"$(PYTHON)" pack_overleaf.py
