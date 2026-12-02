library(tidyverse)
library(dplyr)

combine <- read.csv("data/edge_rushers/er_combine_tracking.csv")
plays <- read.csv("data/edge_rushers/er_plays.csv")
games <- read.csv("data/edge_rushers/er_game_tracking.csv")
players <- read.csv("data/edge_rushers/er_players.csv")

# ---------------------------------------------------------------------------
# 40-yard dash acceleration curves
#   Each 40 attempt is already trimmed to the run itself (first frame is the
#   start, last frame is past the 40-yard line). x is in yards, s in yd/s,
#   a in yd/s^2, sampled at 10 Hz.
# ---------------------------------------------------------------------------
acceleration_curves <- function(combine, players) {
  combine %>%
    filter(drill_type == "FORTY_YARD_DASH", entity_type == "PLAYER") %>%
    mutate(time = as.POSIXct(time, format = "%Y-%m-%dT%H:%M:%OS", tz = "UTC")) %>%
    arrange(nfl_id, attempt, time) %>%
    group_by(nfl_id, attempt) %>%
    mutate(
      t = as.numeric(difftime(time, first(time), units = "secs")),
      dist = sqrt((x - first(x))^2 + (y - first(y))^2)
    ) %>%
    ungroup() %>%
    left_join(players %>% select(nfl_id, display_name, forty), by = "nfl_id") %>%
    mutate(attempt_id = paste(nfl_id, attempt, sep = "_"))
}

forty <- acceleration_curves(combine, players)

dir.create("figures", showWarnings = FALSE)

# 1. acceleration vs time, all attempts + mean curve
mean_curve <- forty %>%
  mutate(t = round(t, 1)) %>%
  group_by(t) %>%
  summarise(a = mean(a), s = mean(s), n = n(), .groups = "drop") %>%
  filter(n >= 10)

p_acc_time <- ggplot(forty, aes(t, a, group = attempt_id)) +
  geom_line(alpha = 0.25, colour = "grey40") +
  geom_line(data = mean_curve, aes(t, a), inherit.aes = FALSE,
            colour = "firebrick", linewidth = 1.2) +
  labs(x = "Time since start (s)", y = expression("Acceleration (yd/s"^2*")"),
       title = "40-yard dash acceleration curves, edge rushers",
       subtitle = sprintf("%d attempts from %d players; red = mean curve",
                          n_distinct(forty$attempt_id), n_distinct(forty$nfl_id))) +
  theme_minimal()
ggsave("figures/forty_accel_vs_time.png", p_acc_time, width = 8, height = 5, dpi = 150)

# 2. acceleration vs distance covered (where in the 40 the player stops accelerating)
p_acc_dist <- ggplot(forty, aes(dist, a, group = attempt_id, colour = forty)) +
  geom_line(alpha = 0.6) +
  geom_vline(xintercept = c(10, 20, 40), linetype = "dashed", colour = "grey60") +
  scale_colour_viridis_c(name = "Official\n40 time (s)", direction = -1) +
  coord_cartesian(xlim = c(0, 42)) +
  labs(x = "Distance from start (yd)", y = expression("Acceleration (yd/s"^2*")"),
       title = "Acceleration by distance, coloured by official 40 time") +
  theme_minimal()
ggsave("figures/forty_accel_vs_distance.png", p_acc_dist, width = 8, height = 5, dpi = 150)

# 3. speed vs time (the integral of the acceleration curve)
p_speed <- ggplot(forty, aes(t, s, group = attempt_id, colour = forty)) +
  geom_line(alpha = 0.6) +
  scale_colour_viridis_c(name = "Official\n40 time (s)", direction = -1) +
  labs(x = "Time since start (s)", y = "Speed (yd/s)",
       title = "40-yard dash speed curves") +
  theme_minimal()
ggsave("figures/forty_speed_vs_time.png", p_speed, width = 8, height = 5, dpi = 150)

# 4. one panel per player, attempts overlaid
p_by_player <- ggplot(forty, aes(t, a, colour = factor(attempt))) +
  geom_line() +
  facet_wrap(~ display_name, ncol = 7) +
  labs(x = "Time since start (s)", y = expression("Acceleration (yd/s"^2*")"),
       colour = "Attempt", title = "40-yard dash acceleration curves by player") +
  theme_minimal(base_size = 8) +
  theme(legend.position = "bottom")
ggsave("figures/forty_accel_by_player.png", p_by_player, width = 12, height = 11, dpi = 150)