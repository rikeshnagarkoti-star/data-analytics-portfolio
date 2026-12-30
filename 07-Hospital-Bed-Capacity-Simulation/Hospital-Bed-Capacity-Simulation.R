# ============================================================
# RISK ANALYSIS - HOME ASSIGNMENT 2
# PROBLEM 3: HOSPITAL BED-CAPACITY SIMULATION
# Standalone script
# ============================================================
suppressPackageStartupMessages({
  library(ggplot2)
  library(tidyr)
  library(scales)
})

set.seed(123)

output_folder <- file.path(getwd(), "RA2_problem3_results")
if (!dir.exists(output_folder)) dir.create(output_folder, recursive = TRUE)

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
# PROBLEM 3: HOSPITAL BED-CAPACITY SIMULATION
# Model:
#   - Daily patient arrivals follow Poisson(lambda = 14.8).
#   - Length of stay is geometric + 1 day, with mean 2.9 days.
#   - Patients are admitted first come, first served while a bed is free;
#     patients who find no free bed go to another hospital (no waiting room).
#   - A bed freed by a discharge is available for intake the next day.
#   - A day meets the target if occupancy is no more than 85% of capacity.
#   - Choose the smallest bed count for which P(target met) >= 0.95.
# ============================================================

cat("\n\n============================================================\n")
cat("PROBLEM 3: HOSPITAL BED-CAPACITY SIMULATION\n")
cat("============================================================\n")

arrival_rate <- 14.8
mean_los <- 2.9
target_occupancy_fraction <- 0.85
target_probability <- 0.95
burn_in_days <- 100
simulation_days <- 10000
validation_days <- 50000
base_seed <- 2026

# ------------------------------------------------------------
# Hospital with a fixed number of beds (used for Tasks 1 and 2)
# ------------------------------------------------------------
# Each bed holds the number of days left for its patient (0 = empty).
# Every day: one day passes (finished stays free their bed), new patients
# arrive, they fill free beds first come first served, the rest are lost.
# The hospital starts empty, so burn-in days are discarded.
simulate_hospital <- function(n_days, beds, lambda = arrival_rate,
                              mean_stay = mean_los, burn_in = burn_in_days) {
  p <- 1 / mean_stay
  total_days <- burn_in + n_days
  remaining <- rep(0, beds)

  occupancy <- numeric(total_days)
  arrivals  <- numeric(total_days)
  lost      <- numeric(total_days)

  for (d in 1:total_days) {
    remaining <- pmax(remaining - 1, 0)
    free      <- which(remaining == 0)
    arr       <- rpois(1, lambda)
    admitted  <- min(arr, length(free))
    if (admitted > 0) {
      # R's geometric distribution counts failures before first success.
      # Adding 1 makes LOS at least 1 day with mean 1/p = mean_stay.
      remaining[free[1:admitted]] <- rgeom(admitted, p) + 1
    }
    occupancy[d] <- sum(remaining > 0) / beds
    arrivals[d]  <- arr
    lost[d]      <- arr - admitted
  }

  keep <- (burn_in + 1):total_days
  data.frame(day = 1:n_days, occupancy = occupancy[keep],
             arrivals = arrivals[keep], lost = lost[keep])
}

# ------------------------------------------------------------
# Task 1: daily occupancy rate with 40 beds over one year
# ------------------------------------------------------------
set.seed(base_seed)
year_40 <- simulate_hospital(n_days = 365, beds = 40)

task1_summary <- data.frame(
  Metric = c("Days simulated", "Minimum occupancy", "1st quartile occupancy",
             "Median occupancy", "Mean occupancy", "3rd quartile occupancy",
             "Maximum occupancy", "Share of days with all 40 beds full"),
  Value = c(365, min(year_40$occupancy),
            unname(quantile(year_40$occupancy, 0.25)),
            median(year_40$occupancy), mean(year_40$occupancy),
            unname(quantile(year_40$occupancy, 0.75)),
            max(year_40$occupancy), mean(year_40$occupancy == 1))
)
cat("\n--- Task 1: occupancy with 40 beds over one year ---\n")
print(task1_summary, row.names = FALSE)
save_csv(task1_summary, "P3_task1_occupancy_40_beds.csv")

# Figure 1: daily occupancy rate with 40 beds over one year
p_occupancy <- ggplot(year_40, aes(x = day, y = occupancy)) +
  geom_line(color = "steelblue", linewidth = 0.5) +
  geom_hline(yintercept = mean(year_40$occupancy), linetype = "dashed",
             color = "firebrick") +
  scale_y_continuous(labels = label_percent(accuracy = 1),
                     limits = c(0, 1)) +
  labs(title = "Simulated Daily Bed Occupancy Rate, 40 Beds",
       subtitle = paste0("One year (365 days); dashed line: mean occupancy = ",
                         percent(mean(year_40$occupancy), accuracy = 0.1)),
       x = "Day", y = "Occupancy rate") +
  report_theme
ggsave(file.path(output_folder, "P3_Figure1_Daily_Occupancy_40_Beds.png"),
       p_occupancy, width = 8, height = 4.8, dpi = 300, bg = "white")

# ------------------------------------------------------------
# Task 2: probability that a patient is sent to another hospital
# ------------------------------------------------------------
set.seed(base_seed)
long_40 <- simulate_hospital(n_days = simulation_days, beds = 40)

p_lost <- sum(long_40$lost) / sum(long_40$arrivals)   # lost / arriving patients
task2_summary <- data.frame(
  Metric = c("Simulation duration (days)", "Mean daily arrivals",
             "Total arriving patients", "Total patients sent elsewhere",
             "P(patient is sent to another hospital)",
             "Share of days with at least one patient sent elsewhere",
             "Long-run mean occupancy",
             "Little's law check: 14.8 x (1 - P) x 2.9 / 40"),
  Value = c(simulation_days, mean(long_40$arrivals), sum(long_40$arrivals),
            sum(long_40$lost), p_lost, mean(long_40$lost > 0),
            mean(long_40$occupancy),
            arrival_rate * (1 - p_lost) * mean_los / 40)
)
cat("\n--- Task 2: patients sent to another hospital (40 beds) ---\n")
print(task2_summary, row.names = FALSE)
save_csv(task2_summary, "P3_task2_patients_sent_elsewhere.csv")

# ------------------------------------------------------------
# Task 3: required number of beds
# ------------------------------------------------------------
# For the capacity search we simulate the daily BED DEMAND, i.e. the number
# of beds that would be occupied if every arriving patient were admitted.
# One demand path is evaluated for every candidate capacity (common random
# numbers). With a bed limit, occupancy can never exceed demand, so this
# search is slightly conservative; near the answer almost no patients are
# turned away, so the difference is negligible (checked below with the
# bed-limited model).
simulate_bed_demand <- function(n_analysis_days, lambda = arrival_rate,
                                mean_stay = mean_los, seed = NULL) {
  if (!is.null(seed)) set.seed(seed)
  n_total <- n_analysis_days + burn_in_days
  arrivals <- rpois(n_total, lambda = lambda)
  demand <- integer(n_total + ceiling(10 * mean_stay) + 5)
  for (day in seq_len(n_total)) {
    n_arrivals <- arrivals[day]
    if (n_arrivals > 0) {
      los <- rgeom(n_arrivals, prob = 1 / mean_stay) + 1
      for (stay in los) {
        end_day <- min(length(demand), day + stay - 1)
        demand[day:end_day] <- demand[day:end_day] + 1L
      }
    }
  }
  list(
    arrivals = arrivals[(burn_in_days + 1):n_total],
    demand = demand[(burn_in_days + 1):n_total]
  )
}

base_sim <- simulate_bed_demand(simulation_days, seed = base_seed)
demand <- base_sim$demand

max_beds <- max(100, ceiling(max(demand) / target_occupancy_fraction) + 10)
bed_candidates <- seq_len(max_beds)
prob_target <- vapply(bed_candidates, function(beds) {
  mean(demand <= target_occupancy_fraction * beds)
}, numeric(1))

eligible <- which(prob_target >= target_probability)
if (length(eligible) == 0) {
  stop("Search limit did not contain a qualifying bed capacity.")
}
required_beds <- bed_candidates[min(eligible)]

capacity_table <- data.frame(
  Beds = bed_candidates,
  Probability_Occupancy_At_Or_Below_85pct = prob_target
)
save_csv(capacity_table, "P3_capacity_search.csv")

cat("\n--- Task 3: required bed capacity ---\n")
cat("Target: P(occupancy <= 85% of capacity) >=", target_probability, "\n")
cat("Estimated minimum bed capacity:", required_beds, "\n")
cat("Estimated probability at this capacity:",
    prob_target[required_beds], "\n")
if (required_beds > 1) {
  cat("Probability at one fewer bed:",
      prob_target[required_beds - 1], "\n")
}

# Independent longer-run validation, evaluated around the estimated threshold.
validation_sim <- simulate_bed_demand(validation_days, seed = base_seed + 1)
demand_validation <- validation_sim$demand
beds_to_check <- seq(max(1, required_beds - 2), required_beds + 2)
validation_table <- data.frame(
  Beds = beds_to_check,
  Days = length(demand_validation),
  Probability_Target_Met = vapply(beds_to_check, function(beds) {
    mean(demand_validation <= target_occupancy_fraction * beds)
  }, numeric(1))
)
validation_table$Monte_Carlo_SE <- sqrt(
  validation_table$Probability_Target_Met *
    (1 - validation_table$Probability_Target_Met) /
    validation_table$Days
)
validation_table$CI95_Lower <- pmax(
  0, validation_table$Probability_Target_Met -
    1.96 * validation_table$Monte_Carlo_SE
)
validation_table$CI95_Upper <- pmin(
  1, validation_table$Probability_Target_Met +
    1.96 * validation_table$Monte_Carlo_SE
)
cat("\n--- 50,000-day capacity validation ---\n")
print(validation_table, row.names = FALSE)
save_csv(validation_table, "P3_capacity_validation.csv")

# Check with the bed-limited model: 50,000 days at 63-65 beds.
set.seed(99)
limited_check <- data.frame(
  Beds = 63:65,
  Probability_Target_Met = vapply(63:65, function(b) {
    mean(simulate_hospital(validation_days, b)$occupancy <=
           target_occupancy_fraction)
  }, numeric(1))
)
cat("\n--- Check with bed limit (50,000 days) ---\n")
print(limited_check, row.names = FALSE)
save_csv(limited_check, "P3_bed_limited_check.csv")

# Sensitivity analysis: +/-10% arrivals and +/-10% average length of stay.
# Use common seeds for repeatable scenario comparisons.
scenario_definitions <- data.frame(
  Scenario = c("Base case", "Arrivals -10%", "Arrivals +10%",
               "Mean stay -10%", "Mean stay +10%"),
  Lambda = c(arrival_rate, arrival_rate * 0.9, arrival_rate * 1.1,
             arrival_rate, arrival_rate),
  Mean_LOS = c(mean_los, mean_los, mean_los,
               mean_los * 0.9, mean_los * 1.1),
  stringsAsFactors = FALSE
)

run_capacity_scenario <- function(lambda, mean_stay, seed) {
  sim <- simulate_bed_demand(
    simulation_days, lambda = lambda, mean_stay = mean_stay, seed = seed
  )
  x <- sim$demand
  search_max <- max(100, ceiling(max(x) / target_occupancy_fraction) + 10)
  candidates <- seq_len(search_max)
  probs <- vapply(candidates, function(beds) {
    mean(x <= target_occupancy_fraction * beds)
  }, numeric(1))
  ok <- which(probs >= target_probability)
  if (!length(ok)) return(NA_integer_)
  candidates[min(ok)]
}

scenario_definitions$Required_Beds <- mapply(
  run_capacity_scenario,
  lambda = scenario_definitions$Lambda,
  mean_stay = scenario_definitions$Mean_LOS,
  seed = base_seed + seq_len(nrow(scenario_definitions))
)
cat("\n--- Hospital sensitivity analysis ---\n")
print(scenario_definitions, row.names = FALSE)
save_csv(scenario_definitions, "P3_sensitivity_analysis.csv")

# Figure 2: capacity versus probability of staying within 85% occupancy.
capacity_plot_df <- data.frame(
  Beds = bed_candidates,
  Probability = prob_target
)
p_capacity <- ggplot(capacity_plot_df, aes(x = Beds, y = Probability)) +
  geom_line(color = "steelblue", linewidth = 0.8) +
  geom_hline(yintercept = target_probability, linetype = "dashed",
             color = "firebrick") +
  geom_vline(xintercept = required_beds, linetype = "dotted",
             color = "darkgreen") +
  coord_cartesian(ylim = c(max(0, min(prob_target) - 0.02), 1)) +
  labs(title = "Bed Capacity and Probability of Meeting the Occupancy Target",
       subtitle = "Target: occupancy no greater than 85% of capacity on at least 95% of days",
       x = "Number of beds", y = "Estimated probability") +
  report_theme
ggsave(file.path(output_folder, "P3_Figure2_Capacity_Probability.png"),
       p_capacity, width = 8, height = 4.8, dpi = 300, bg = "white")


# Final summary for Problem 3 only.
problem3_summary <- c(
  "RISK ANALYSIS - PROBLEM 3: HOSPITAL BED CAPACITY",
  paste0("Daily arrival rate: ", arrival_rate),
  paste0("Mean length of stay (days): ", mean_los),
  paste0("Mean occupancy with 40 beds (one year): ", round(mean(year_40$occupancy), 4)),
  paste0("Probability a patient is sent elsewhere (40 beds): ", round(p_lost, 4)),
  paste0("Occupancy threshold: ", target_occupancy_fraction),
  paste0("Required target probability: ", target_probability),
  paste0("Estimated required capacity: ", required_beds, " beds"),
  paste0("Estimated probability at required capacity: ", round(prob_target[required_beds], 4)),
  "Model assumptions: Poisson arrivals, geometric length of stay plus one day,",
  "first-come-first-served admission, and patients without a bed sent elsewhere."
)
writeLines(problem3_summary, file.path(output_folder, "P3_Analysis_Summary.txt"))
cat("\n", paste(problem3_summary, collapse = "\n"), "\n")
cat("\nProblem 3 outputs saved in: ", normalizePath(output_folder, winslash = "/", mustWork = FALSE), "\n")
cat("Problem 3 script completed.\n")
