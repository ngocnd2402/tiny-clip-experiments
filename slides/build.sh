#!/bin/bash
# Build: needs tectonic or any TeX Live (beamer, pgfplots, booktabs, amsmath)
cd "$(dirname "$0")" && tectonic -X compile main.tex && mv main.pdf CLIP_slides.pdf
