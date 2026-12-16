# Paper

Nothing in `figures/` and no PDF is tracked; build them with the commands below. Run the Python
steps from the repository root with the package installed (`pip install -e ".[dev]"`)
and XSPEC available to xspectrampoline (`$HEADAS` set).

## Figures

```
python paper/make_schematic.py                         # figures/schematic.pdf
python paper/make_figures.py                           # spectra, orbit, images, sigma1, numbers
python scripts/simulate_campaign.py --targets bh ns    # hours: data/campaign_{bh,ns}.npz
python paper/make_figures.py --stages campaign numbers # figures/campaign.pdf, numbers.txt
```

`make_figures.py` writes the numbers the text quotes to `figures/numbers.txt` and
`numbers.json`, and caches its slow stages in `figures/orbit.npz` and `figures/sigma1.npz`;
`--replot` redraws the orbit figures from the cache, and `--stages` runs a subset.

## Paper

```
cd paper
pdflatex main && bibtex main && pdflatex main && pdflatex main
```

or `latexmk -pdf main` in `paper/`. This writes `paper/main.pdf`.
