# Cloud Waste Analytics Lab

This Cloudwaste Analytics Lab project was collaboratively developed by Allen Yuan, Vineet Reddy, Madhumitha Chandrasekaran, Jhih Syuan Lin, Jojo Jiang, and Dahai Huang.

This repository is now centered on one presentation-friendly Module 2 story for INDENG 243:

**Use request-time VM metadata to predict lifetime, test whether lifetime-aware packing reduces avoidable machine capacity, and translate the result into energy and CO2 terms.**

The project is intentionally framed for a technical graduate-student audience rather than expert datacenter engineers. The code, report, notebook, and slide deck all tell the same simple story.

## Repository Layout

- `data/packing_trace_zone_a_v1.sqlite`: Azure Packing Trace V1 source database.
- `AzureTracesForPacking2020.md`: local dataset description and citation info.
- `module1/README.md`: short Module 1 context.
- `module2/run_module2_pipeline.py`: one-command pipeline entrypoint.
- `module2/src/pipeline.py`: end-to-end modeling, simulation, and impact conversion.
- `module2/outputs/`: generated JSON summaries, CSV tables, and figures.
- `module2/notebook.ipynb`: final submission notebook.
- `module2/paper/module2_paper.tex`: final report.
- `module2/presentation/module2_presentation.tex`: presentation PDF source.
- `module2/presentation/speaker_notes.md`: 8 to 10 minute talk track.

## Quick Start

```bash
python3 -m pip install --user -r requirements.txt
python3 module2/run_module2_pipeline.py --output-dir module2/outputs
python3 module2/build_latex_metrics.py
python3 module2/build_notebook.py
jupyter nbconvert --to notebook --execute --inplace module2/notebook.ipynb
```

Optional PDF builds:

```bash
cd module2/paper
pdflatex -interaction=nonstopmode -halt-on-error module2_paper.tex
pdflatex -interaction=nonstopmode -halt-on-error module2_paper.tex

cd ../presentation
pdflatex -interaction=nonstopmode -halt-on-error module2_presentation.tex
pdflatex -interaction=nonstopmode -halt-on-error module2_presentation.tex
```

## Core Outputs

- `module2/outputs/summary.json`
- `module2/outputs/dataset_summary.json`
- `module2/outputs/model_results.csv`
- `module2/outputs/simulation_results.csv`
- `module2/outputs/bootstrap_summary.json`
- `module2/outputs/impact_summary.json`
- `module2/outputs/report_metrics.tex`
- `module2/outputs/plots/final_storyboard.png`

## What Changed

- The project is now grounded in environmental impact first, not scheduler internals first.
- The analysis emphasizes easy-to-understand results: workload shape, model validation, system effect, and CO2 translation.
- The submission package now includes a report, notebook, slide deck, and speaker notes that align directly to the Module 2 rubric.
