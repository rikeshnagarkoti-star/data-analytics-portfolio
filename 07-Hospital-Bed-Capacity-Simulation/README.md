# Hospital Bed Capacity Simulation Using Monte Carlo Methods

**Tools:** R, Monte Carlo Simulation, Statistical Modelling  
**Project type:** Academic group project – Group 17  
**Course:** Risk Analysis

## Overview

A group project using Monte Carlo simulation to estimate hospital bed capacity under uncertain patient demand.

The study modelled daily patient arrivals, lengths of stay, hospital occupancy and patient diversion when no beds were available. The main objective was to estimate the minimum number of beds required to keep occupancy at or below 85% on at least 95% of days.

## Methodology

- Modelled daily patient arrivals using a Poisson distribution with a mean of 14.8 patients per day.
- Modelled patient length of stay using a geometric distribution with a mean of 2.9 days.
- Simulated hospital occupancy with an initial capacity of 40 beds.
- Applied a first-come, first-served admission process.
- Estimated the probability of patients being diverted to another hospital when capacity was full.
- Used Monte Carlo simulation to investigate the relationship between bed capacity and occupancy.
- Evaluated the required capacity against a target of no more than 85% occupancy on at least 95% of days.
- Conducted validation simulations and sensitivity analysis by changing patient arrivals and average length of stay.

## Key Findings

- With 40 beds, the simulated mean occupancy was approximately 94.6%.
- All 40 beds were occupied on 52% of simulated days.
- Approximately 12.21% of arriving patients were sent to another hospital.
- The analysis identified **64 beds** as the minimum capacity meeting the target in the main simulation.
- A separate 50,000-day validation simulation supported the 64-bed estimate.
- Sensitivity analysis indicated that the required capacity decreased to 58 beds when demand decreased by 10%, and increased to 70 beds when demand increased by 10%.

## Skills Demonstrated

- R programming
- Monte Carlo simulation
- Statistical modelling
- Probability distributions
- Hospital capacity and occupancy analysis
- Simulation-based decision support
- Sensitivity analysis
- Data visualisation
- Interpretation of simulation results
- Model validation and evaluation

## Limitations

The model assumes a constant daily arrival rate and independent patient lengths of stay. It does not account for patient severity, staffing constraints, different ward types, seasonal patterns or planned admissions. The findings should therefore be interpreted within the assumptions of the simulation.

## Project Materials

The final report, R scripts and supporting visualisations will be added here.
