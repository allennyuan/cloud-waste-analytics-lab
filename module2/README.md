# Module 2: Systems Analytics

## Final Question

Can a request-time lifetime score reduce avoidable cloud capacity, and what would that mean for electricity use and CO2?

## Deliverables

- `outputs/`: generated tables, JSON summaries, and plots.
- `notebook.ipynb`: submission-friendly narrative notebook.
- `paper/module2_paper.tex`: written report.
- `presentation/module2_presentation.tex`: presentation PDF source.
- `presentation/speaker_notes.md`: talk track for the final presentation.

## Pipeline

Run the full experiment:

```bash
python3 module2/run_module2_pipeline.py --output-dir module2/outputs
```

Generate LaTeX metrics and notebook:

```bash
python3 module2/build_latex_metrics.py
python3 module2/build_notebook.py
jupyter nbconvert --to notebook --execute --inplace module2/notebook.ipynb
```

## What the pipeline does

1. Loads Azure Packing Trace V1 and builds a clean modeling frame.
2. Predicts VM lifetime from request-time features.
3. Compares first-fit, best-fit, and lifetime-aware packing.
4. Bootstraps the system comparison.
5. Converts capacity changes into kWh, CO2, and electricity cost scenarios.

## Rubric Mapping

- Model description and justification: report Section 3 and slides 3 to 5.
- Validation and performance: report Section 4 and slides 4 to 6.
- Limitations and challenges: report Section 6 and slide 8.
- Real-world relevance and ethics: report Sections 1 and 6 and slides 1, 7, and 8.
- Presentation quality: slide deck plus `speaker_notes.md`.
