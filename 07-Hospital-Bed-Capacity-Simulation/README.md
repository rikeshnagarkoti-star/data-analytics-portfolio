# Hospital Bed Capacity Simulation Using Monte Carlo Methods

**Tools:** R, Monte Carlo Simulation, Statistical Modelling, ggplot2  
**Project type:** Academic group project – Group 17  
**Course:** Risk Analysis

## Overview

A group project using Monte Carlo simulation to investigate hospital bed capacity, patient arrivals, length of stay and occupancy levels.

The study modelled daily patient arrivals and hospital admissions to estimate patient diversion and determine the number of beds required to meet a specified occupancy target.

## My Contribution

Contributed to the simulation, statistical analysis, interpretation of results and preparation of the project report.

## Data and Methodology

- Modelled daily patient arrivals using a Poisson distribution with a mean of 14.8 patients per day.
- Modelled patient length of stay using a geometric distribution with a mean of 2.9 days.
- Simulated hospital admissions using a first-come, first-served approach.
- Assumed patients were sent to another hospital when no beds were available.
- Simulated daily occupancy for a 40-bed hospital over one year, excluding a 100-day burn-in period.
- Used a 10,000-day simulation to estimate the probability of patient diversion.
- Applied Monte Carlo simulation to identify the minimum capacity required to meet the occupancy target.
- Conducted a 50,000-day validation simulation and sensitivity analysis.

## Key Findings

- With 40 beds, average occupancy was approximately 94.6%, and all beds were occupied on 52% of days.
- Approximately 12.21% of arriving patients were sent to another hospital.
- The simulation identified 64 beds as the minimum capacity required to achieve an occupancy rate of no more than 85% on at least 95% of days.
- A separate 50,000-day validation simulation supported the 64-bed result.
- Sensitivity analysis indicated that the required capacity decreased to 58 beds when arrivals or average length of stay decreased by 10%, and increased to 70 beds when either increased by 10%.

## Skills Demonstrated

- R programming
- Monte Carlo simulation
- Statistical modelling
- Probability distributions
- Simulation-based capacity planning
- Sensitivity analysis
- Data visualisation using ggplot2
- Statistical interpretation and reporting

## Project Materials

- `Hospital-Bed-Capacity-Simulation.pdf` – Final research report
- `Hospital-Bed-Capacity-Simulation.R` – R simulation and analysis script
- `Hospital-Bed-Capacity-Simulation-Presentation.pptx` – PowerPoint presentation
- `Hospital-Bed-Capacity-Simulation-Presentation.pdf` – PDF version of the presentation
