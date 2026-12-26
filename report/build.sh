#!/bin/bash
# Builds report/report.pdf (inside the ce403-latex container or any TeX Live).
cd "$(dirname "$0")" || exit 1
pdflatex -interaction=nonstopmode -halt-on-error report.tex > build.log || { tail -30 build.log; exit 1; }
pdflatex -interaction=nonstopmode -halt-on-error report.tex > build.log
grep -E "Overfull|undefined|Output written" build.log | head -20
rm -f report.aux report.log report.out build.log
