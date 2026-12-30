# ============================================================
# RISK ANALYSIS - HOME ASSIGNMENT 2
# PROBLEM 1: INTEL AND SSAB-A INVESTMENT PORTFOLIO SIMULATION
# Standalone script
# ============================================================
# ============================================================
# RISK ANALYSIS - HOME ASSIGNMENT 2
# CLEAN, REPRODUCIBLE SCRIPT FOR PROBLEMS 1 AND 3
#
# Problem 1: Intel + SSAB-A investment portfolio simulation
# Problem 3: Hospital bed-capacity simulation
#
# Packages: quantmod, xts, ggplot2, tidyr, scales
# Install once if needed:
# install.packages(c("quantmod", "xts", "ggplot2", "tidyr", "scales"))
# ============================================================

suppressPackageStartupMessages({
  library(quantmod)
  library(xts)
  library(ggplot2)
  library(tidyr)
  library(scales)
})

set.seed(123)


output_folder <- file.path(getwd(), "RA2_problem1_results")
if (!dir.exists(output_folder)) dir.create(output_folder, recursive = TRUE)

# Helper: save a data frame as CSV in the output folder.
save_csv <- function(x, filename) {
  write.csv(x, file.path(output_folder, filename), row.names = FALSE)
}

report_theme <- theme_minimal(base_size = 12) +
  theme(
    plot.title = element_text(face = "bold", size = 14),
    plot.subtitle = element_text(color = "grey40", size = 10),
    axis.title = element_text(face = "bold"),
    panel.grid.minor = element_blank(),
    legend.position = "bottom",
    legend.title = element_blank()
  )

# ============================================================
# PROBLEM 1: INTEL AND SSAB-A PORTFOLIO SIMULATION
# ============================================================

cat("\n\n============================================================\n")
cat("PROBLEM 1: INTEL AND SSAB-A PORTFOLIO SIMULATION\n")
cat("============================================================\n")

# -----------------------------
# 1. Download historical prices
# -----------------------------
download_start <- as.Date("2012-01-01")
download_end   <- as.Date("2026-07-01") # Yahoo 'to' date is exclusive
investment_date <- as.Date("2022-01-01")
actual_end_date <- as.Date("2026-06-30")

getSymbols("INTC", src = "yahoo",
           from = download_start, to = download_end, auto.assign = TRUE)
getSymbols("SSAB-A.ST", src = "yahoo",
           from = download_start, to = download_end, auto.assign = TRUE)
getSymbols("USDSEK=X", src = "yahoo",
           from = download_start, to = download_end, auto.assign = TRUE)

intel_raw <- Cl(INTC)
ssab_raw <- Cl(`SSAB-A.ST`)
usdsek_raw <- Cl(`USDSEK=X`)

# Merge and align price observations. USDSEK=X is SEK per USD.
raw_prices <- na.omit(merge(intel_raw, ssab_raw, usdsek_raw))
colnames(raw_prices) <- c("Intel_USD", "SSAB_SEK", "SEK_per_USD")

# Convert SSAB-A prices into USD so both holdings use the same currency.
prices <- na.omit(merge(
  raw_prices$Intel_USD,
  raw_prices$SSAB_SEK / raw_prices$SEK_per_USD
))
colnames(prices) <- c("Intel_USD", "SSAB_USD")

if (NROW(prices) < 100) {
  stop("Too few aligned price observations. Check Yahoo Finance data access.")
}

# -----------------------------
# 2. Construct daily log returns
# -----------------------------
returns_all <- na.omit(diff(log(prices)))
colnames(returns_all) <- c("Intel", "SSAB")

# Estimate parameters only from the pre-investment period, 2012-2021.
estimation_start <- as.Date("2012-01-01")
estimation_end <- as.Date("2021-12-31")
estimation_returns <- returns_all[
  index(returns_all) >= estimation_start &
    index(returns_all) <= estimation_end
]

if (NROW(estimation_returns) < 500) {
  stop("Too few observations in the estimation period.")
}

mu <- colMeans(estimation_returns)
sigma_cov <- cov(estimation_returns)
sigma <- sqrt(diag(sigma_cov))
correlation <- cor(estimation_returns)

parameter_table <- data.frame(
  Stock = c("Intel", "SSAB-A (USD-converted)"),
  Daily_Mean_Log_Return = as.numeric(mu),
  Daily_Variance = diag(sigma_cov),
  Daily_Standard_Deviation = as.numeric(sigma),
  Annualized_Mean_Approx = as.numeric(mu * 252),
  Annualized_Volatility = as.numeric(sigma * sqrt(252))
)
cat("\n--- Estimated parameters (2012-2021) ---\n")
print(parameter_table, row.names = FALSE)
cat("\n--- Historical return correlation ---\n")
print(correlation)
save_csv(parameter_table, "P1_parameter_estimates.csv")
save_csv(data.frame(Stock1 = "Intel", Stock2 = "SSAB-A (USD-converted)",
                    Correlation = correlation[1, 2]),
         "P1_historical_correlation.csv")

# -----------------------------
# 3. Set up initial portfolio
# -----------------------------
# Use the first common price date on or after the start of 2022.
investment_rows <- which(index(prices) >= investment_date)
if (length(investment_rows) == 0) stop("No investment-date prices found.")
start_idx <- investment_rows[1]
start_date_actual <- as.Date(index(prices)[start_idx])
S0 <- as.numeric(prices[start_idx, ])
names(S0) <- c("Intel", "SSAB")

initial_investment <- 1000
initial_each <- initial_investment / 2
shares <- initial_each / S0

# Use the number of observed trading-day intervals from investment date
# through the last common price date in June 2026 as the horizon.
actual_rows <- which(index(prices) >= start_date_actual &
                       index(prices) <= actual_end_date)
if (length(actual_rows) < 100) stop("Insufficient actual-period price data.")
actual_end_idx <- tail(actual_rows, 1)
horizon_days <- actual_end_idx - start_idx
if (horizon_days < 100) stop("Calculated simulation horizon is too short.")

cat("\n--- Initial portfolio ---\n")
cat("Investment date:", as.character(start_date_actual), "\n")
cat("Intel initial price (USD):", S0["Intel"], "\n")
cat("SSAB initial price (USD):", S0["SSAB"], "\n")
cat("Initial amount per stock (USD):", initial_each, "\n")
cat("Intel shares:", shares["Intel"], "\n")
cat("SSAB shares:", shares["SSAB"], "\n")
cat("Forecast horizon (trading-day intervals):", horizon_days, "\n")

# -----------------------------
# 4. Monte Carlo simulation
# -----------------------------
# Simulate a bivariate normal daily-log-return vector using the empirical
# covariance matrix, preserving the estimated historical correlation.
n_sim <- 10000
set.seed(123)

# Cholesky factorization: t(chol(Sigma)) gives a factor L with L %*% t(L)=Sigma.
L <- t(chol(sigma_cov))
Z <- matrix(rnorm(horizon_days * 2 * n_sim), nrow = 2)
# Generate in manageable blocks to avoid creating a huge daily-path array.
final_value <- numeric(n_sim)

block_size <- 500
for (first_sim in seq(1, n_sim, by = block_size)) {
  ids <- first_sim:min(first_sim + block_size - 1, n_sim)
  n_block <- length(ids)
  # Array dimensions: asset x day x simulation
  Z_block <- array(rnorm(2 * horizon_days * n_block),
                   dim = c(2, horizon_days, n_block))
  correlated <- array(NA_real_, dim = c(2, horizon_days, n_block))
  for (d in seq_len(horizon_days)) {
    correlated[, d, ] <- L %*% matrix(Z_block[, d, ], nrow = 2) +
      matrix(mu, nrow = 2, ncol = n_block)
  }
  cumulative_returns <- apply(correlated, c(1, 3), sum)
  if (n_block == 1) cumulative_returns <- matrix(cumulative_returns, nrow = 2)
  final_prices <- sweep(exp(cumulative_returns), 1, S0, "*")
  values <- shares["Intel"] * final_prices[1, ] +
    shares["SSAB"] * final_prices[2, ]
  final_value[ids] <- as.numeric(values)
}

profit_loss <- final_value - initial_investment
profit_probability <- mean(profit_loss > 0)
mc_se_profit_probability <- sqrt(profit_probability *
                                   (1 - profit_probability) / n_sim)
profit_probability_ci <- pmax(0, pmin(1,
                                      profit_probability + c(-1, 1) * 1.96 * mc_se_profit_probability))

simulation_summary <- data.frame(
  Metric = c("Number of simulations", "Horizon trading days",
             "Expected final portfolio value (USD)",
             "Median final portfolio value (USD)",
             "Expected profit/loss (USD)",
             "Probability of profit",
             "Monte Carlo SE of profit probability",
             "Approx. 95% lower CI for profit probability",
             "Approx. 95% upper CI for profit probability",
             "Probability of loss",
             "5th percentile final value (USD)",
             "95th percentile final value (USD)"),
  Value = c(n_sim, horizon_days, mean(final_value), median(final_value),
            mean(profit_loss), profit_probability, mc_se_profit_probability,
            profit_probability_ci[1], profit_probability_ci[2],
            mean(profit_loss < 0),
            unname(quantile(final_value, 0.05)),
            unname(quantile(final_value, 0.95)))
)
cat("\n--- Monte Carlo portfolio results ---\n")
print(simulation_summary, row.names = FALSE)
save_csv(simulation_summary, "P1_simulation_summary.csv")

# -----------------------------
# 5. Compare with actual outcome
# -----------------------------
actual_prices <- as.numeric(prices[actual_end_idx, ])
names(actual_prices) <- c("Intel", "SSAB")
actual_stock_values <- shares * actual_prices
actual_total_value <- sum(actual_stock_values)
actual_profit <- actual_total_value - initial_investment
actual_return <- actual_profit / initial_investment

actual_summary <- data.frame(
  Metric = c("Actual end date", "Intel end price (USD)",
             "SSAB end price (USD)", "Actual Intel holding (USD)",
             "Actual SSAB holding (USD)", "Actual final portfolio value (USD)",
             "Actual profit/loss (USD)", "Actual return (%)",
             "Actual value minus simulated mean (USD)",
             "Actual outcome percentile in simulated distribution"),
  Value = c(as.character(index(prices)[actual_end_idx]),
            actual_prices["Intel"], actual_prices["SSAB"],
            actual_stock_values["Intel"], actual_stock_values["SSAB"],
            actual_total_value, actual_profit, actual_return * 100,
            actual_total_value - mean(final_value),
            mean(final_value <= actual_total_value))
)
cat("\n--- Actual portfolio outcome ---\n")
print(actual_summary, row.names = FALSE)
save_csv(actual_summary, "P1_actual_vs_simulated.csv")

# -----------------------------
# 6. Sensitivity to estimation window
# -----------------------------
estimate_and_simulate <- function(start_est, end_est, seed_value,
                                  simulations = 5000) {
  r <- returns_all[index(returns_all) >= as.Date(start_est) &
                     index(returns_all) <= as.Date(end_est)]
  if (NROW(r) < 100) stop("Too few observations for sensitivity window.")
  mu_s <- colMeans(r)
  cov_s <- cov(r)
  L_s <- t(chol(cov_s))
  set.seed(seed_value)
  vals <- numeric(simulations)
  bs <- 250
  for (first_sim in seq(1, simulations, by = bs)) {
    ids <- first_sim:min(first_sim + bs - 1, simulations)
    nb <- length(ids)
    z <- array(rnorm(2 * horizon_days * nb),
               dim = c(2, horizon_days, nb))
    cum <- matrix(0, nrow = 2, ncol = nb)
    for (d in seq_len(horizon_days)) {
      daily <- L_s %*% matrix(z[, d, ], nrow = 2) +
        matrix(mu_s, nrow = 2, ncol = nb)
      cum <- cum + daily
    }
    fp <- sweep(exp(cum), 1, S0, "*")
    vals[ids] <- as.numeric(shares["Intel"] * fp[1, ] +
                              shares["SSAB"] * fp[2, ])
  }
  pprofit <- mean(vals > initial_investment)
  c(Expected = mean(vals), Median = median(vals),
    Probability_Profit = pprofit,
    Q05 = unname(quantile(vals, 0.05)),
    Q95 = unname(quantile(vals, 0.95)))
}

sens_2012_2021 <- estimate_and_simulate("2012-01-01", "2021-12-31", 2012)
sens_2017_2021 <- estimate_and_simulate("2017-01-01", "2021-12-31", 2017)
sensitivity_table <- data.frame(
  Estimation_Window = c("2012-2021", "2017-2021"),
  Expected_Final_Value = c(sens_2012_2021["Expected"],
                           sens_2017_2021["Expected"]),
  Median_Final_Value = c(sens_2012_2021["Median"],
                         sens_2017_2021["Median"]),
  Probability_Profit = c(sens_2012_2021["Probability_Profit"],
                         sens_2017_2021["Probability_Profit"]),
  Q05_Final_Value = c(sens_2012_2021["Q05"], sens_2017_2021["Q05"]),
  Q95_Final_Value = c(sens_2012_2021["Q95"], sens_2017_2021["Q95"])
)
cat("\n--- Estimation-window sensitivity (5,000 simulations each) ---\n")
print(sensitivity_table, row.names = FALSE)
save_csv(sensitivity_table, "P1_estimation_window_sensitivity.csv")

# -----------------------------
# 7. Return diagnostics
# -----------------------------
skewness_base <- function(x) {
  x <- as.numeric(na.omit(x))
  m <- mean(x); s <- sd(x)
  if (s == 0) return(NA_real_)
  mean((x - m)^3) / s^3
}
excess_kurtosis_base <- function(x) {
  x <- as.numeric(na.omit(x))
  m <- mean(x); s <- sd(x)
  if (s == 0) return(NA_real_)
  mean((x - m)^4) / s^4 - 3
}
diagnostic_table <- data.frame(
  Stock = c("Intel", "SSAB-A (USD-converted)"),
  N = c(NROW(estimation_returns), NROW(estimation_returns)),
  Mean = as.numeric(mu),
  SD = as.numeric(sigma),
  Skewness = c(skewness_base(estimation_returns$Intel),
               skewness_base(estimation_returns$SSAB)),
  Excess_Kurtosis = c(excess_kurtosis_base(estimation_returns$Intel),
                      excess_kurtosis_base(estimation_returns$SSAB)),
  Fraction_Beyond_3SD = c(
    mean(abs(as.numeric(estimation_returns$Intel) -
               mean(estimation_returns$Intel)) >
           3 * sd(estimation_returns$Intel)),
    mean(abs(as.numeric(estimation_returns$SSAB) -
               mean(estimation_returns$SSAB)) >
           3 * sd(estimation_returns$SSAB))
  ),
  Fraction_Beyond_4SD = c(
    mean(abs(as.numeric(estimation_returns$Intel) -
               mean(estimation_returns$Intel)) >
           4 * sd(estimation_returns$Intel)),
    mean(abs(as.numeric(estimation_returns$SSAB) -
               mean(estimation_returns$SSAB)) >
           4 * sd(estimation_returns$SSAB))
  )
)
cat("\n--- Return-distribution diagnostics ---\n")
print(diagnostic_table, row.names = FALSE)
save_csv(diagnostic_table, "P1_return_diagnostics.csv")

# Figure 1: return distributions
returns_df <- data.frame(
  Intel = as.numeric(estimation_returns$Intel),
  SSAB = as.numeric(estimation_returns$SSAB)
) |>
  pivot_longer(cols = everything(), names_to = "Stock",
               values_to = "LogReturn") |>
  drop_na()

p_returns <- ggplot(returns_df, aes(x = LogReturn)) +
  geom_histogram(aes(y = after_stat(density)), bins = 45,
                 fill = "steelblue", color = "white") +
  geom_density(color = "firebrick", linewidth = 0.8) +
  facet_wrap(~Stock, scales = "free") +
  scale_x_continuous(labels = label_percent(accuracy = 1)) +
  labs(title = "Historical Daily Log-Return Distributions",
       subtitle = "Estimation period: 2012-2021; SSAB returns include USD/SEK movements",
       x = "Daily log return", y = "Density") +
  report_theme
ggsave(file.path(output_folder, "P1_Figure1_Return_Distributions.png"),
       p_returns, width = 8, height = 4.8, dpi = 300, bg = "white")

# Figure 2: simulated final portfolio values, log scale
portfolio_df <- data.frame(FinalValue = final_value)
p_portfolio <- ggplot(portfolio_df, aes(x = FinalValue)) +
  geom_histogram(bins = 65, fill = "steelblue", color = "white") +
  geom_vline(xintercept = initial_investment, linetype = "dashed",
             color = "darkorange", linewidth = 0.9) +
  geom_vline(xintercept = actual_total_value, linetype = "dotted",
             color = "firebrick", linewidth = 0.9) +
  geom_vline(xintercept = mean(final_value), linetype = "solid",
             color = "darkgreen", linewidth = 0.9) +
  scale_x_log10(labels = label_dollar()) +
  labs(title = "Simulated Final Portfolio-Value Distribution",
       subtitle = "10,000 Monte Carlo outcomes; vertical lines: initial, actual, simulated mean",
       x = "Final portfolio value (USD, logarithmic scale)",
       y = "Number of simulations") +
  report_theme
ggsave(file.path(output_folder, "P1_Figure2_Portfolio_Distribution.png"),
       p_portfolio, width = 8, height = 4.8, dpi = 300, bg = "white")

# Figure 3: Q-Q plots for checking normal-return assumption
png(file.path(output_folder, "P1_Figure3_Return_QQ_Plots.png"),
    width = 1800, height = 850, res = 150)
par(mfrow = c(1, 2))
qqnorm(as.numeric(estimation_returns$Intel),
       main = "Intel daily log returns")
qqline(as.numeric(estimation_returns$Intel), col = "red", lwd = 2)
qqnorm(as.numeric(estimation_returns$SSAB),
       main = "SSAB-A USD daily log returns")
qqline(as.numeric(estimation_returns$SSAB), col = "red", lwd = 2)
dev.off()

# Figure 4: historical daily return scatter plot and correlation
scatter_df <- data.frame(
  Intel = as.numeric(estimation_returns$Intel),
  SSAB = as.numeric(estimation_returns$SSAB)
)
p_scatter <- ggplot(scatter_df, aes(x = Intel, y = SSAB)) +
  geom_point(alpha = 0.45, size = 1) +
  geom_smooth(method = "lm", se = FALSE, color = "firebrick") +
  scale_x_continuous(labels = label_percent(accuracy = 1)) +
  scale_y_continuous(labels = label_percent(accuracy = 1)) +
  labs(title = "Relationship Between Intel and SSAB-A Daily Returns",
       subtitle = paste0("Historical correlation = ",
                         round(correlation[1, 2], 3)),
       x = "Intel daily log return", y = "SSAB-A daily log return (USD)") +
  report_theme
ggsave(file.path(output_folder, "P1_Figure4_Return_Correlation.png"),
       p_scatter, width = 7.5, height = 5, dpi = 300, bg = "white")

cat("\nProblem 1 completed. Figures and CSV summaries saved in:\n",
    output_folder, "\n")

# ============================================================

# Final summary for Problem 1 only.
problem1_summary <- c(
  "RISK ANALYSIS - PROBLEM 1: INVESTMENT PORTFOLIO",
  paste0("Estimation period: ", estimation_start, " to ", estimation_end),
  paste0("Investment date: ", start_date_actual),
  paste0("Simulation horizon: ", horizon_days, " trading-day intervals"),
  paste0("Simulations: ", n_sim),
  paste0("Expected final portfolio value (USD): ", round(mean(final_value), 2)),
  paste0("Median final portfolio value (USD): ", round(median(final_value), 2)),
  paste0("Probability of profit: ", round(profit_probability, 4)),
  paste0("Actual final portfolio value (USD): ", round(actual_total_value, 2)),
  paste0("Actual profit/loss (USD): ", round(actual_profit, 2)),
  paste0("Historical return correlation: ", round(correlation[1, 2], 4)),
  "Model assumptions: historical 2012-2021 daily log returns, bivariate normal returns,",
  "constant parameters, fixed holdings, and no rebalancing, taxes, or transaction costs."
)
writeLines(problem1_summary, file.path(output_folder, "P1_Analysis_Summary.txt"))
cat("\n", paste(problem1_summary, collapse = "\n"), "\n")
cat("\nProblem 1 outputs saved in: ", normalizePath(output_folder, winslash = "/", mustWork = FALSE), "\n")
cat("Problem 1 script completed.\n")
