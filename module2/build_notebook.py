#!/usr/bin/env python3
"""Generate the final Module 2 notebook from pipeline outputs."""

from pathlib import Path

import nbformat as nbf


ROOT = Path(__file__).resolve().parent.parent
MODULE2 = ROOT / "module2"
NOTEBOOK_PATH = MODULE2 / "notebook.ipynb"


def main() -> None:
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    nb.metadata["language_info"] = {"name": "python", "version": "3.10"}

    cells = []
    cells.append(
        nbf.v4.new_markdown_cell(
            """# INDENG 243 Module 2: Cloud Waste, Energy, and CO2

This notebook is the submission-friendly version of the project. It does not rerun the heavy Azure trace pipeline; it reads the generated artifacts in `module2/outputs/` and explains the results in plain language.

## One-sentence story
Predict VM lifetime from request-time metadata, use that signal to pack VMs more intelligently, and translate the capacity change into energy and emissions terms."""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """from pathlib import Path
import json
import pandas as pd
from IPython.display import Image, Markdown, display

ROOT = Path.cwd().resolve().parent if Path.cwd().name == "module2" else Path.cwd().resolve()
MODULE2 = ROOT / "module2"
OUT = MODULE2 / "outputs"
PLOTS = OUT / "plots"

summary = json.loads((OUT / "summary.json").read_text())
dataset_summary = json.loads((OUT / "dataset_summary.json").read_text())
bootstrap_summary = json.loads((OUT / "bootstrap_summary.json").read_text())
impact_summary = json.loads((OUT / "impact_summary.json").read_text())
model_results = pd.read_csv(OUT / "model_results.csv")
sim_results = pd.read_csv(OUT / "simulation_results.csv")

display(Markdown(
    f\"**Headline:** {summary['headline_findings']['workload']} "
    f"{summary['headline_findings']['model']} "
    f"{summary['headline_findings']['system']} "
    f"{summary['headline_findings']['impact']}\"
))"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            """## 1. Why this project matters

The project asks a simple question that judges can evaluate quickly:

**Can better VM packing reduce unnecessary cloud capacity, and what would that mean for electricity use and CO2?**

That framing matters because the Azure trace does not contain live CPU or memory telemetry. Instead, the project studies a real scheduler decision that still has environmental consequences: if the scheduler keeps more machines active than necessary, those machines draw electricity and create avoidable emissions."""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            """## 2. Dataset, processing, and waste definition

The data source is Azure Packing Trace V1, a large VM allocation trace released for packing research. For this notebook:

1. Keep VMs with known positive lifetime.
2. Join each VM to the average resource profile of its VM type.
3. Build simple request-time features such as priority, start hour, tenant size, and VM-type popularity.
4. Define **waste** as extra active machine time caused by less effective placement."""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """counts = dataset_summary['counts']
bands = dataset_summary['lifetime_bands']

dataset_table = pd.DataFrame([
    {"Metric": "Total VM rows", "Value": counts["total_vms"]},
    {"Metric": "Rows with known positive lifetime", "Value": counts["valid_vms_for_modeling"]},
    {"Metric": "Censored VMs", "Value": counts["censored_vms"]},
    {"Metric": "Censored share (%)", "Value": counts["censored_share_pct"]},
    {"Metric": "Distinct tenants", "Value": counts["unique_tenants"]},
    {"Metric": "Distinct VM types", "Value": counts["unique_vmtypes"]},
    {"Metric": "Share ending within 1 hour (%)", "Value": bands["under_1_hour_share_pct"]},
])
display(dataset_table)
display(Image(filename=str(PLOTS / "data_overview.png")))"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            """## 3. Modeling objective, model choice, and alternatives

The model does **not** try to predict user demand or business value. It predicts **VM lifetime** from request-time metadata so the scheduler can distinguish shorter jobs from longer jobs before placement.

Models used:

- `Linear Regression`: interpretable baseline.
- `HistGradientBoosting`: stronger non-linear model, tuned with randomized cross-validation.

Alternatives considered but not used as the final narrative:

- A rule based only on priority: too weak because VM type and tenant patterns still matter.
- More complex survival modeling: not worth the presentation cost for this course, especially with censored rows and a short presentation window."""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """display(model_results.round(3))
display(Image(filename=str(PLOTS / "model_performance.png")))"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            """## 4. System experiment

The system test compares three packing strategies:

1. `First-Fit`: simple baseline.
2. `Best-Fit`: stronger heuristic baseline.
3. `Lifetime-Aware`: sort small arrival windows using the predicted lifetime score, then apply best-fit.

Why this design is easy to defend:

- It uses only information available at arrival time.
- It isolates whether the model changes an actual system decision.
- It measures outcomes that judges can understand: peak machines, active machine-days, and utilization."""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """display(sim_results.round(3))

bootstrap_rows = []
for strategy, metrics in bootstrap_summary.items():
    bootstrap_rows.append({
        "Strategy": strategy,
        "Peak mean": metrics["peak_machines"]["mean"],
        "Peak 95% low": metrics["peak_machines"]["ci_low"],
        "Peak 95% high": metrics["peak_machines"]["ci_high"],
        "Machine-days mean": metrics["total_machine_days"]["mean"],
        "Machine-days 95% low": metrics["total_machine_days"]["ci_low"],
        "Machine-days 95% high": metrics["total_machine_days"]["ci_high"],
    })

display(pd.DataFrame(bootstrap_rows).round(2))
display(Image(filename=str(PLOTS / "simulation_comparison.png")))
display(Image(filename=str(PLOTS / "bootstrap_peak_ci.png")))"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            """## 5. Environmental translation

Once the simulation reports machine-time savings, the project converts that result into three practical units:

- electricity (`kWh`)
- emissions (`kgCO2e`)
- electricity cost (`USD`)

These are **scenario-based** translations, not guaranteed production savings. The report keeps this distinction explicit because the bootstrap intervals still show uncertainty."""
        )
    )

    cells.append(
        nbf.v4.new_code_cell(
            """impact_table = pd.DataFrame(impact_summary["scenario_table"])[[
    "scenario",
    "machine_days_saved",
    "energy_kwh_saved",
    "emissions_kgco2e_saved",
    "cost_usd_saved",
]]
display(impact_table.round(2))
display(Image(filename=str(PLOTS / "impact_scenarios.png")))
display(Image(filename=str(PLOTS / "final_storyboard.png")))"""
        )
    )

    cells.append(
        nbf.v4.new_markdown_cell(
            """## 6. Limitations, ethics, and conclusion

Main limitations:

- No direct utilization telemetry, so waste is inferred through placement efficiency.
- One Azure zone, so the result should be treated as a strong case study rather than a universal cloud law.
- Censored rows and bootstrap overlap mean the final environmental claim should stay directional.

Ethics and deployment note:

Even if the model improves packing, a real deployment would still need fairness checks, rollback rules, and service-level safeguards before changing production scheduling.

## Bottom line

This project succeeds when presented as a practical environmental analytics story:

- cloud workloads are dominated by very short jobs,
- lifetime can be predicted better than a simple linear baseline,
- that signal changes packing behavior,
- and even modest capacity changes can be translated into electricity and CO2 terms."""
        )
    )

    nb["cells"] = cells
    NOTEBOOK_PATH.write_text(nbf.writes(nb), encoding="utf-8")


if __name__ == "__main__":
    main()
