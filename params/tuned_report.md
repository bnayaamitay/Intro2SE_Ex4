# Tuning report

200 candidates, each raced on 16 training scenarios (random A0 tracks, camera a little off on purpose). Score: mean laps per race, a race ends at the first off-track.

- defaults: **2.73** laps
- best: **4.46** laps

| Parameter | Range | Defaults | Best |
|---|---|---|---|
| `steer_lookahead_cm` | 6-16 | 9 | 15.9 |
| `steer_gain` | 0.8-1.3 | 1 | 1.23 |
| `speed_table.0` | 45-90 | 70 | 64.5 |
| `speed_table.1` | 25-60 | 45 | 38.2 |
| `speed_table.2` | 12-30 | 20 | 24.8 |
| `cap_dashes` | 15-40 | 25 | 32.7 |
| `cap_one_edge` | 10-30 | 15 | 23.6 |
| `speed_rise_per_frame` | 1-6 | 3 | 5.21 |
| `turn_commit_wheel` | 10-35 | 15 | 24.4 |
| `turn_commit_s` | 0.4-1.2 | 0.8 | 0.653 |
| `turn_commit_ramp` | 0-4 | 1.5 | 2.07 |
| `turn_commit_speed` | 12-30 | 20 | 28 |

Ten best candidates:

| Rank | Laps | `steer_lookahead_cm` | `steer_gain` | `speed_table.0` | `speed_table.1` | `speed_table.2` | `cap_dashes` | `cap_one_edge` | `speed_rise_per_frame` | `turn_commit_wheel` | `turn_commit_s` | `turn_commit_ramp` | `turn_commit_speed` |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 4.46 | 15.9 | 1.23 | 64.5 | 38.2 | 24.8 | 32.7 | 23.6 | 5.21 | 24.4 | 0.653 | 2.07 | 28 |
| 2 | 4.46 | 15.9 | 1.23 | 64.5 | 38.2 | 24.8 | 32.7 | 23.6 | 5.21 | 24.4 | 0.733 | 2.07 | 28 |
| 3 | 4.46 | 15.9 | 1.23 | 64.5 | 38.2 | 24.8 | 32.7 | 23.6 | 5.21 | 24.4 | 0.813 | 2.07 | 28 |
| 4 | 4.46 | 15.9 | 1.23 | 64.5 | 38.2 | 24.8 | 32.7 | 23.6 | 5.21 | 24.4 | 0.813 | 2.07 | 28 |
| 5 | 4.46 | 15.9 | 1.23 | 64.5 | 38.2 | 24.8 | 32.7 | 23.6 | 5.21 | 24.4 | 0.893 | 2.07 | 28 |
| 6 | 4.40 | 15.9 | 1.23 | 64.5 | 38.2 | 24.8 | 32.7 | 23.6 | 5.21 | 21.9 | 0.733 | 2.07 | 28 |
| 7 | 4.40 | 15.9 | 1.23 | 64.5 | 38.2 | 24.8 | 32.7 | 23.6 | 5.21 | 21.9 | 0.813 | 2.07 | 28 |
| 8 | 4.36 | 15.9 | 1.23 | 69 | 38.2 | 24.8 | 32.7 | 23.6 | 5.21 | 24.4 | 0.733 | 2.07 | 28 |
| 9 | 4.36 | 15.9 | 1.23 | 69 | 38.2 | 24.8 | 32.7 | 23.6 | 5.21 | 24.4 | 0.813 | 2.07 | 28 |
| 10 | 4.33 | 15.9 | 1.23 | 64.5 | 38.2 | 24.8 | 32.7 | 23.6 | 5.21 | 24.4 | 0.653 | 2.07 | 29.8 |
