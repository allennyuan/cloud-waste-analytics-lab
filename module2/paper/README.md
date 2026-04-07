# Module 2 Paper

Primary source: `module2_paper.tex`

Before compiling, build the latest metrics macros:

```bash
python3 module2/run_module2_pipeline.py --output-dir module2/outputs
python3 module2/build_latex_metrics.py
```

Then compile from this directory:

```bash
pdflatex -interaction=nonstopmode -halt-on-error module2_paper.tex
pdflatex -interaction=nonstopmode -halt-on-error module2_paper.tex
```

The paper reads figures from `../outputs/plots/` and numeric macros from `../outputs/report_metrics.tex`.
