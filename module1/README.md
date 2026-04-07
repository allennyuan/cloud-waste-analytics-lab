# Module 1: Exploratory Analytics Context

Module 1 established the project scope and data framing:

- **Dataset source**: Azure Packing Trace V1 (`data/packing_trace_zone_a_v1.sqlite`), documented in `AzureTracesForPacking2020.md`.
- **Why this dataset**: It is large enough for realistic cloud-allocation analysis, but still runnable on local hardware.
- **Processing focus**: lifetime creation (`endtime - starttime`), resource profile joins from `vmType`, and quality checks for censored VMs (`NULL endtime`).
- **Main limitation**: no observed usage telemetry (only request/allocation metadata), so waste is studied via packing efficiency rather than request-vs-actual usage gaps.

This directly motivates Module 2:

**predict lifetime -> improve packing decisions -> estimate capacity/energy/carbon/cost impact.**
