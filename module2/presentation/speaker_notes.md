# Module 2 Speaker Notes

Target length: about 8 to 9 minutes total.

## Slide 1: Title

Say: "Our project is about cloud waste. We wanted to know whether better VM packing could reduce unnecessary active machines, and what that would mean for electricity use and CO2."

## Slide 2: Data and waste definition

Say: "We used Azure Packing Trace V1. The trace tells us when VMs arrive, when they end, their priority, and their requested resource profile. It does not give live CPU or memory usage, so we define waste as extra active machine time caused by weaker placement decisions."

Say: "One key descriptive finding is that the workload is dominated by short jobs. That makes lifetime prediction operationally useful."

## Slide 3: Model choice

Say: "We compare a simple linear baseline against a tuned gradient boosting model. The goal is not to predict every exact lifetime perfectly. The goal is to produce a useful lifetime score the scheduler can act on."

Say: "We kept the model menu small on purpose because this is a class project and we wanted a defensible story, not a giant benchmark."

## Slide 4: Validation result

Say: "The tuned model clearly beats the linear baseline on holdout error. We also check whether the lifetime score separates short and long jobs better. That matters because the scheduler mainly needs a better ranking signal."

## Slide 5: System experiment

Say: "Prediction alone is not enough. We test whether the lifetime score actually changes a systems decision. We compare first-fit, best-fit, and a lifetime-aware version that sorts a short arrival window before packing."

Say: "This is the most important slide conceptually, because it connects analytics to a real-world decision."

## Slide 6: System results

Say: "This table and chart show the operational effect. Best-fit is the strong baseline. The lifetime-aware policy changes peak machines and machine-days relative to that baseline."

Say: "We also bootstrap the result so we do not overclaim from one simulation run."

## Slide 7: Environmental translation

Say: "Once we have machine-time savings, we translate them into kWh, CO2, and electricity cost. These are scenario-based estimates under explicit assumptions about server power, PUE, and grid carbon intensity."

Say: "This is how we ground the result in environmental impact, which is the main motivation of the project."

## Slide 8: Limits and takeaway

Say: "The limits are important. We only have one Azure zone, no live utilization telemetry, and some uncertainty intervals still overlap zero. So our claim is directional, not absolute."

Say: "The takeaway is still useful: simple request-time analytics can change packing behavior, and even modest changes matter when translated into energy and CO2 terms."
