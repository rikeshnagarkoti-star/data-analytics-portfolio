# Investment Portfolio Risk Analysis Using Monte Carlo Simulation

**Tools:** R, quantmod, Monte Carlo Simulation, Statistical Analysis  
**Project type:** Academic group project – Group 17  
**Course:** Risk Analysis

## Overview

A group project analysing investment uncertainty using Monte Carlo simulation. The study examined an initial USD 1,000 portfolio divided equally between Intel Corporation (INTC) and SSAB AB Series A (SSAB-A.ST).

Historical daily price data from 2012–2021 were used to estimate return characteristics and simulate possible portfolio outcomes from January 2022 to June 2026. The simulated results were compared with the actual performance of the portfolio.

## Data Preparation and Methodology

- Collected historical daily stock prices for Intel and SSAB using Yahoo Finance and the R `quantmod` package.
- Collected USD/SEK exchange-rate data to convert SSAB prices into USD.
- Calculated daily log-returns and estimated mean returns, variance and volatility.
- Examined the relationship between the two assets using correlation analysis.
- Used histograms and Q-Q plots to investigate return distributions and assess normality.
- Applied a correlated bivariate normal model to generate 10,000 Monte Carlo simulation paths.
- Simulated portfolio values over 968 common trading days, assuming fixed share holdings.
- Conducted sensitivity analysis using different historical estimation periods.
- Compared simulated portfolio outcomes with the actual portfolio performance.

## Key Findings

- The primary simulation estimated an expected final portfolio value of **$1,531.63** from the initial $1,000 investment.
- The estimated probability of profit was **66.43%**, compared with a 33.57% probability of loss.
- The simulated 5th–95th percentile range of final portfolio values was approximately **$498.13–$3,406.58**.
- The historical correlation between Intel and SSAB daily returns was approximately **0.246**, indicating a modest positive relationship.
- The actual portfolio value reached **$2,108.38** by June 30, 2026, representing a return of approximately **110.84%**.
- The actual result was around the **80th percentile** of the simulated distribution.
- Sensitivity analysis showed that the expected final portfolio value and probability of profit changed when a shorter historical estimation period was used.

## Skills Demonstrated

- R programming and financial data analysis
- Historical stock-price data collection
- Data preparation and currency conversion
- Daily log-return calculations
- Statistical analysis and correlation
- Monte Carlo simulation
- Portfolio risk analysis
- Sensitivity analysis
- Data visualisation and interpretation
- Critical evaluation of model assumptions

## Limitations

The analysis assumed normally distributed daily returns and constant return parameters and correlation throughout the simulation period. The Q-Q plots indicated fat tails in both assets, meaning the normal model may underestimate the likelihood of extreme daily returns.

The analysis also excluded dividends, transaction costs, taxes and portfolio rebalancing. These assumptions mean the results should be interpreted as a model-based risk analysis, not a precise prediction of future investment performance.

## Project Materials

- `Investment-Portfolio-Risk-Analysis.pdf` – Final research report
- `Investment-Portfolio-Risk-Analysis.R` – R analysis and Monte Carlo simulation script
- `Investment-Portfolio-Risk-Analysis-Presentation.pptx` – Presentation slides
- `Investment-Portfolio-Risk-Analysis-Presentation.pdf` – PDF version of the presentation
