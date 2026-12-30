
# ============================================================
# PROBLEM 1: INTEL AND SSAB-A PORTFOLIO SIMULATION
# Initial investment: $1,000 on the first trading day of 2022
# Simulation horizon: 4.5 years, 252 trading days per year
# ============================================================


# ------------------------------------------------------------
# 1. INSTALL AND LOAD PACKAGES
# ------------------------------------------------------------

# Run once if packages are not installed:
# install.packages(c("quantmod", "xts", "ggplot2", "tidyr", "scales"))

library(quantmod)
library(xts)
library(ggplot2)
library(tidyr)
library(scales)


# ------------------------------------------------------------
# 2. DOWNLOAD DAILY CLOSING PRICES
# ------------------------------------------------------------

start_date <- "2022-01-01"
end_date <- "2026-07-01"

getSymbols("INTC", src = "yahoo",
           from = start_date, to = end_date)

getSymbols("SSAB-A.ST", src = "yahoo",
           from = start_date, to = end_date)

getSymbols("USDSEK=X", src = "yahoo",
           from = start_date, to = end_date)

intel_close <- Cl(INTC)
ssab_close <- Cl(`SSAB-A.ST`)
usdsek_close <- Cl(`USDSEK=X`)



# ------------------------------------------------------------
# 3. ALIGN PRICE DATA AND CONVERT SSAB-A TO USD
# ------------------------------------------------------------

# Merge the three price series using common trading dates
prices <- na.omit(
  merge(intel_close, ssab_close, usdsek_close)
)

colnames(prices) <- c(
  "Intel_USD",
  "SSAB_SEK",
  "SEK_per_USD"
)

# Convert SSAB-A from SEK to USD
intel_usd <- prices$Intel_USD
ssab_usd <- prices$SSAB_SEK / prices$SEK_per_USD

# Align both USD price series
usd_prices <- na.omit(
  merge(intel_usd, ssab_usd)
)

colnames(usd_prices) <- c("Intel", "SSAB")


# ------------------------------------------------------------
# 4. CALCULATE RETURNS BEFORE ALIGNING RETURN SERIES
# ------------------------------------------------------------

# Calculate returns separately on each asset's available
# consecutive price observations
intel_returns_all <- diff(log(intel_usd))
ssab_returns_all <- diff(log(ssab_usd))

# Align the return series by their dates
returns <- na.omit(
  merge(intel_returns_all, ssab_returns_all)
)

colnames(returns) <- c("Intel", "SSAB")

intel_returns <- returns$Intel
ssab_returns <- returns$SSAB

# Check the time gaps between aligned return observations
return_dates <- index(returns)

cat("Number of aligned return observations:", NROW(returns), "\n")
cat("Largest gap between return dates:",
    max(diff(as.numeric(return_dates))), "calendar days\n")


# ------------------------------------------------------------
# 4. CALCULATE DAILY LOG RETURNS
# ------------------------------------------------------------

returns <- na.omit(diff(log(usd_prices)))

intel_returns <- returns$Intel
ssab_returns <- returns$SSAB


# ------------------------------------------------------------
# 5. ESTIMATE MEAN AND VARIANCE OF DAILY LOG RETURNS
# ------------------------------------------------------------

intel_mu <- as.numeric(mean(intel_returns))
intel_var <- as.numeric(var(intel_returns))

ssab_mu <- as.numeric(mean(ssab_returns))
ssab_var <- as.numeric(var(ssab_returns))

cat("\n--- Estimated daily log-return parameters ---\n")
cat("Intel mean:", intel_mu, "\n")
cat("Intel variance:", intel_var, "\n")
cat("Intel standard deviation:", sqrt(intel_var), "\n")

cat("SSAB mean (USD):", ssab_mu, "\n")
cat("SSAB variance (USD):", ssab_var, "\n")
cat("SSAB standard deviation (USD):", sqrt(ssab_var), "\n")


# ------------------------------------------------------------
# 6. INITIAL INVESTMENT ON FIRST COMMON TRADING DAY
# ------------------------------------------------------------

initial_investment <- 1000
initial_intel <- 500
initial_ssab <- 500

S0_intel <- as.numeric(first(usd_prices$Intel))
S0_ssab <- as.numeric(first(usd_prices$SSAB))

intel_shares <- initial_intel / S0_intel
ssab_shares <- initial_ssab / S0_ssab

cat("\n--- Initial portfolio ---\n")
cat("Starting date:", as.character(index(usd_prices)[1]), "\n")
cat("Intel starting price (USD):", S0_intel, "\n")
cat("SSAB starting price (USD):", S0_ssab, "\n")
cat("Amount invested in Intel (USD):", initial_intel, "\n")
cat("Amount invested in SSAB (USD):", initial_ssab, "\n")
cat("Intel shares:", intel_shares, "\n")
cat("SSAB shares:", ssab_shares, "\n")


# ------------------------------------------------------------
# 7. SIMULATE DAILY LOG RETURNS
# ------------------------------------------------------------

set.seed(123)

days <- round(4.5 * 252)
n_sim <- 10000

intel_sigma <- sqrt(intel_var)
ssab_sigma <- sqrt(ssab_var)

intel_sim_returns <- matrix(
  rnorm(
    days * n_sim,
    mean = intel_mu,
    sd = intel_sigma
  ),
  nrow = days,
  ncol = n_sim
)

ssab_sim_returns <- matrix(
  rnorm(
    days * n_sim,
    mean = ssab_mu,
    sd = ssab_sigma
  ),
  nrow = days,
  ncol = n_sim
)


# ------------------------------------------------------------
# 8. CALCULATE SIMULATED FINAL STOCK PRICES
# ------------------------------------------------------------

intel_final <- S0_intel * exp(colSums(intel_sim_returns))
ssab_final <- S0_ssab * exp(colSums(ssab_sim_returns))


# ------------------------------------------------------------
# 9. CALCULATE FINAL PORTFOLIO VALUE AND PROFIT/LOSS
# ------------------------------------------------------------

intel_value <- intel_shares * intel_final
ssab_value <- ssab_shares * ssab_final

total_value <- intel_value + ssab_value
profit_loss <- total_value - initial_investment

cat("\n--- Simulation results ---\n")
cat("Number of simulations:", n_sim, "\n")
cat("Forecast trading days:", days, "\n")
cat("Expected final portfolio value (USD):",
    mean(total_value), "\n")
cat("Expected profit/loss (USD):",
    mean(profit_loss), "\n")
cat("Probability of making a profit:",
    mean(profit_loss > 0), "\n")
cat("Probability of a loss:",
    mean(profit_loss < 0), "\n")

cat("\nProfit/loss quantiles (USD):\n")
print(quantile(profit_loss, probs = c(0.05, 0.50, 0.95)))

cat("\nFinal portfolio value quantiles (USD):\n")
print(quantile(total_value, probs = c(0.05, 0.50, 0.95)))


# ------------------------------------------------------------
# 10. CALCULATE ACTUAL PORTFOLIO VALUE AT END OF JUNE 2026
# ------------------------------------------------------------

june_prices <- prices["2026-06"]

if (NROW(june_prices) == 0) {
  stop("No June 2026 price data found. Check the downloaded data.")
}

intel_end <- as.numeric(last(june_prices$Intel_USD))
ssab_end_sek <- as.numeric(last(june_prices$SSAB_SEK))
usdsek_end <- as.numeric(last(june_prices$SEK_per_USD))

intel_actual_value <- intel_shares * intel_end
ssab_actual_value <- ssab_shares * ssab_end_sek / usdsek_end

actual_total_value <- intel_actual_value + ssab_actual_value
actual_profit_loss <- actual_total_value - initial_investment
actual_return_pct <- 100 * actual_profit_loss / initial_investment

# This is the variable used in Plot 4.
actual_final_value <- as.numeric(actual_total_value)

cat("\n--- Actual portfolio result: last common trading day of June 2026 ---\n")
cat("Intel closing price (USD):", intel_end, "\n")
cat("SSAB closing price (SEK):", ssab_end_sek, "\n")
cat("USDSEK exchange rate (SEK per USD):", usdsek_end, "\n")
cat("Actual Intel holding value (USD):", intel_actual_value, "\n")
cat("Actual SSAB holding value (USD):", ssab_actual_value, "\n")
cat("Actual final portfolio value (USD):", actual_total_value, "\n")
cat("Actual profit/loss (USD):", actual_profit_loss, "\n")
cat("Actual return (%):", actual_return_pct, "\n")

cat("\n--- Actual vs. simulated expected result ---\n")
cat("Actual value minus simulated expected value (USD):",
    actual_total_value - mean(total_value), "\n")


# ------------------------------------------------------------
# 11. SET A CLEAN THEME FOR THE PLOTS
# ------------------------------------------------------------

my_theme <- theme_minimal(base_size = 13) +
  theme(
    plot.title = element_text(face = "bold", size = 15),
    plot.subtitle = element_text(color = "grey40"),
    axis.title = element_text(face = "bold"),
    panel.grid.minor = element_blank()
  )



# ============================================================
# PROBLEM 1 — FINAL REPORT-READY PLOTS
# Produces 3 figures:
# 1. Daily log-return distributions
# 2. Final portfolio-value distribution
# 3. Simulated vs. actual stock prices (both stocks)
#
# Run AFTER the main simulation code.
# ============================================================

# Install once if needed:
# install.packages(c("ggplot2", "tidyr", "scales"))

library(ggplot2)
library(tidyr)
library(scales)

# Consistent, clean report style
report_theme <- theme_minimal(base_size = 12) +
  theme(
    plot.title = element_text(face = "bold", size = 15),
    plot.subtitle = element_text(color = "grey40", size = 10),
    axis.title = element_text(face = "bold", size = 11),
    panel.grid.minor = element_blank(),
    legend.position = "bottom",
    legend.title = element_blank(),
    strip.text = element_text(face = "bold", size = 11),
    plot.title.position = "plot"
  )


# ============================================================
# FIGURE 1 — DAILY LOG-RETURN DISTRIBUTIONS
# ============================================================

returns_df <- data.frame(
  Intel = as.numeric(intel_returns),
  SSAB = as.numeric(ssab_returns)
) |>
  pivot_longer(
    cols = everything(),
    names_to = "Stock",
    values_to = "LogReturn"
  ) |>
  drop_na()

p_returns <- ggplot(
  returns_df,
  aes(x = LogReturn, fill = Stock)
) +
  geom_histogram(
    aes(y = after_stat(density)),
    bins = 45,
    color = "white",
    linewidth = 0.2,
    alpha = 0.8
  ) +
  geom_density(
    color = "#333333",
    linewidth = 0.8,
    fill = NA
  ) +
  facet_wrap(
    ~ Stock,
    scales = "free"
  ) +
  scale_fill_manual(
    values = c(
      "Intel" = "#4C78A8",
      "SSAB" = "#72B7B2"
    )
  ) +
  scale_x_continuous(
    labels = label_percent(accuracy = 1),
    breaks = breaks_pretty(n = 5)
  ) +
  labs(
    title = "Distribution of Daily Log Returns",
    subtitle = "Historical returns for Intel and SSAB-A, expressed in USD",
    x = "Daily log return",
    y = "Density"
  ) +
  report_theme +
  theme(legend.position = "none")

print(p_returns)


# ============================================================
# FIGURE 2 — FINAL PORTFOLIO-VALUE DISTRIBUTION
# ============================================================

portfolio_df <- data.frame(
  FinalValue = as.numeric(total_value)
) |>
  drop_na() |>
  filter(FinalValue > 0)

# Values used for the reference lines
actual_final_value <- as.numeric(actual_total_value)
simulated_mean <- mean(portfolio_df$FinalValue)
initial_value <- as.numeric(initial_investment)

markers_df <- data.frame(
  Label = c(
    "Initial investment",
    "Actual result",
    "Simulated mean"
  ),
  Value = c(
    initial_value,
    actual_final_value,
    simulated_mean
  )
)

# Compact, non-overlapping dollar labels
portfolio_breaks <- c(
  500, 1000, 2000, 5000, 10000, 20000, 50000, 100000
)

portfolio_labels <- c(
  "$500", "$1k", "$2k", "$5k",
  "$10k", "$20k", "$50k", "$100k"
)

p_portfolio <- ggplot(
  portfolio_df,
  aes(x = FinalValue)
) +
  geom_histogram(
    bins = 65,
    fill = "#4C78A8",
    color = "white",
    linewidth = 0.2,
    alpha = 0.9
  ) +
  geom_vline(
    data = markers_df,
    aes(
      xintercept = Value,
      color = Label,
      linetype = Label
    ),
    linewidth = 1
  ) +
  scale_x_log10(
    breaks = portfolio_breaks,
    labels = portfolio_labels
  ) +
  scale_color_manual(
    values = c(
      "Initial investment" = "#F58518",
      "Actual result" = "#E45756",
      "Simulated mean" = "#54A24B"
    )
  ) +
  scale_linetype_manual(
    values = c(
      "Initial investment" = "dashed",
      "Actual result" = "dotted",
      "Simulated mean" = "solid"
    )
  ) +
  labs(
    title = "Distribution of Final Portfolio Values",
    subtitle = "10,000 simulated outcomes; logarithmic horizontal axis",
    x = "Final portfolio value (USD, log scale)",
    y = "Number of simulations",
    color = NULL,
    linetype = NULL
  ) +
  report_theme +
  theme(
    legend.position = "bottom",
    axis.text.x = element_text(size = 9)
  )

print(p_portfolio)


# ============================================================
# FIGURE 3 — SIMULATED VS. ACTUAL STOCK PRICES
# Intel and SSAB-A shown in separate panels
# Each panel has its own y-axis scale.
# ============================================================

set.seed(456)

n_paths <- 40
days_plot <- days

# Simulate illustrative paths for Intel
intel_plot_returns <- matrix(
  rnorm(
    days_plot * n_paths,
    mean = intel_mu,
    sd = sqrt(intel_var)
  ),
  nrow = days_plot,
  ncol = n_paths
)

intel_plot_prices <- S0_intel * exp(
  apply(intel_plot_returns, 2, cumsum)
)

intel_sim_df <- do.call(
  rbind,
  lapply(seq_len(n_paths), function(i) {
    data.frame(
      Day = 0:days_plot,
      Price = c(S0_intel, intel_plot_prices[, i]),
      Stock = "Intel",
      Path = factor(i)
    )
  })
)

# Simulate illustrative paths for SSAB-A
ssab_plot_returns <- matrix(
  rnorm(
    days_plot * n_paths,
    mean = ssab_mu,
    sd = sqrt(ssab_var)
  ),
  nrow = days_plot,
  ncol = n_paths
)

ssab_plot_prices <- S0_ssab * exp(
  apply(ssab_plot_returns, 2, cumsum)
)

ssab_sim_df <- do.call(
  rbind,
  lapply(seq_len(n_paths), function(i) {
    data.frame(
      Day = 0:days_plot,
      Price = c(S0_ssab, ssab_plot_prices[, i]),
      Stock = "SSAB-A",
      Path = factor(i)
    )
  })
)

simulated_prices_df <- rbind(
  intel_sim_df,
  ssab_sim_df
)

# Historical prices, indexed from the first common observation
intel_actual_df <- data.frame(
  Day = seq_len(NROW(intel_usd)) - 1,
  Price = as.numeric(intel_usd),
  Stock = "Intel"
)

ssab_actual_df <- data.frame(
  Day = seq_len(NROW(ssab_usd)) - 1,
  Price = as.numeric(ssab_usd),
  Stock = "SSAB-A"
)

actual_prices_df <- rbind(
  intel_actual_df,
  ssab_actual_df
)

p_prices <- ggplot() +
  geom_line(
    data = simulated_prices_df,
    aes(
      x = Day,
      y = Price,
      group = interaction(Stock, Path)
    ),
    color = "#4C78A8",
    alpha = 0.16,
    linewidth = 0.45
  ) +
  geom_line(
    data = actual_prices_df,
    aes(
      x = Day,
      y = Price
    ),
    color = "#E45756",
    linewidth = 0.9
  ) +
  facet_wrap(
    ~ Stock,
    scales = "free_y",
    ncol = 2
  ) +
  scale_y_continuous(
    labels = label_dollar()
  ) +
  scale_x_continuous(
    breaks = breaks_pretty(n = 5)
  ) +
  labs(
    title = "Simulated vs. Actual Stock Prices",
    subtitle = "Blue: 40 illustrative simulated paths | Red: historical prices",
    x = "Trading-day index",
    y = "Stock price (USD)"
  ) +
  report_theme +
  theme(
    legend.position = "none",
    axis.text.x = element_text(size = 9)
  )

print(p_prices)

# ============================================================
# SAVE FINAL FIGURES TO YOUR RA 2 FOLDER
# ============================================================

output_folder <- "C:/Users/USERf/Downloads/RA 2"

# Create the folder if it does not exist
if (!dir.exists(output_folder)) {
  dir.create(output_folder, recursive = TRUE)
}

# Save Figure 1: Daily log-return distributions
ggsave(
  filename = file.path(output_folder, "Figure1_Daily_Log_Returns.png"),
  plot = p_returns,
  width = 8,
  height = 4.8,
  dpi = 300,
  bg = "white"
)

# Save Figure 2: Final portfolio-value distribution
ggsave(
  filename = file.path(output_folder, "Figure2_Portfolio_Value_Distribution.png"),
  plot = p_portfolio,
  width = 8,
  height = 4.8,
  dpi = 300,
  bg = "white"
)

# Save Figure 3: Simulated vs. actual stock prices
ggsave(
  filename = file.path(output_folder, "Figure3_Simulated_vs_Actual_Prices.png"),
  plot = p_prices,
  width = 10,
  height = 5.5,
  dpi = 300,
  bg = "white"
)

cat("All three figures saved to:", output_folder, "\n")
# ============================================================
# END OF PLOTTING CODE
# ============================================================
