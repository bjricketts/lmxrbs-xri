# Paper

Nothing in `figures/` and no PDF is tracked; build them with the commands below. Run the Python
steps from the repository root with the package installed (`pip install -e ".[dev]"`)
and XSPEC available to xspectrampoline (`$HEADAS` set).

## Figures

```
python paper/make_schematic.py                         # figures/schematic.pdf
python paper/make_figures.py                           # spectra, orbit, images, sigma1, numbers
python scripts/simulate_campaign.py --targets bh ns    # ~25 min: data/campaign_{bh,ns}_chunks.npz
python scripts/simulate_campaign.py --targets bh --visit 3.72e5 --data data/forecast  # ~45 min
python scripts/simulate_campaign.py --targets ns --visit 6.27e5 --data data/forecast  # ~55 min
python scripts/simulate_timing.py --models bh --n-visits 10 --visit 1e5               # ~2 h
python paper/make_figures.py --stages campaign scaling timing numbers
```

The campaigns (`data/campaign_*_chunks.npz`, `data/forecast/`) are small and tracked, so
the campaign and scaling figures need no simulation. The timing visits
(`data/timing_bh.npz`, ~20 MB of binned light curves) are not tracked: run
`simulate_timing.py` for the timing figure and its numbers.

`make_figures.py` writes the numbers the text quotes to `figures/numbers.txt` and
`numbers.json`, and caches its slow stages in `figures/orbit.npz` and `figures/sigma1.npz`;
`--replot` redraws the orbit figures from the cache, and `--stages` runs a subset.

## Paper

```
cd paper
pdflatex main && bibtex main && pdflatex main && pdflatex main
```

or `latexmk -pdf main` in `paper/`. This writes `paper/main.pdf`.
