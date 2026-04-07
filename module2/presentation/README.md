# Module 2 Presentation

Primary source: `module2_presentation.tex`

Before compiling, make sure the pipeline has been run and `module2/outputs/report_metrics.tex` exists:

```bash
python3 module2/run_module2_pipeline.py --output-dir module2/outputs
python3 module2/build_latex_metrics.py
```

Then compile from this directory:

```bash
pdflatex -interaction=nonstopmode -halt-on-error module2_presentation.tex
pdflatex -interaction=nonstopmode -halt-on-error module2_presentation.tex
```

Helpful companion file:

- `speaker_notes.md`: short script for the 8 to 10 minute presentation.
