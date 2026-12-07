# Tuning report

200 candidates, each raced on 16 training scenarios (random A0 tracks, camera a little off on purpose). Score: mean laps per race, a race ends at the first off-track.

- defaults: **2.91** laps
- best: **4.58** laps

| Parameter | Range | Defaults | Best |
|---|---|---|---|
| `steer_lookahead_cm` | 14-24 | 18 | 14.5 |
| `steer_gain` | 0.8-1.3 | 1 | 0.961 |
| `speed_table.0` | 45-90 | 70 | 48.7 |
| `speed_table.1` | 25-60 | 45 | 33.8 |
| `speed_table.2` | 12-30 | 20 | 14.2 |
| `cap_dashes` | 15-40 | 25 | 24.3 |
| `cap_one_edge` | 10-30 | 15 | 16.8 |
| `speed_rise_per_frame` | 1-6 | 3 | 1.02 |
| `turn_commit_wheel` | 10-35 | 15 | 13.3 |
| `turn_commit_s` | 0.4-1.2 | 0.8 | 1.11 |
| `turn_commit_ramp` | 0-4 | 1.5 | 1.78 |
| `turn_commit_speed` | 12-30 | 20 | 12.7 |

Ten best candidates:

| Rank | Laps | `steer_lookahead_cm` | `steer_gain` | `speed_table.0` | `speed_table.1` | `speed_table.2` | `cap_dashes` | `cap_one_edge` | `speed_rise_per_frame` | `turn_commit_wheel` | `turn_commit_s` | `turn_commit_ramp` | `turn_commit_speed` |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 4.58 | 14.5 | 0.961 | 48.7 | 33.8 | 14.2 | 24.3 | 16.8 | 1.02 | 13.3 | 1.11 | 1.78 | 12.7 |
| 2 | 4.41 | 14.5 | 0.961 | 48.7 | 33.8 | 14.2 | 24.3 | 16.8 | 1.02 | 13.3 | 1.11 | 1.38 | 12.7 |
| 3 | 4.35 | 14.5 | 0.961 | 48.7 | 33.8 | 14.2 | 24.3 | 16.8 | 1.02 | 10.8 | 1.11 | 1.38 | 12.7 |
| 4 | 4.35 | 14.5 | 0.961 | 48.7 | 33.8 | 14.2 | 24.3 | 16.8 | 1.02 | 10 | 1.11 | 1.38 | 12.7 |
| 5 | 4.29 | 14.5 | 0.961 | 48.7 | 33.8 | 14.2 | 24.3 | 16.8 | 1.02 | 13.3 | 1.11 | 1.78 | 14.5 |
| 6 | 4.28 | 14.5 | 0.961 | 48.7 | 33.8 | 14.2 | 24.3 | 16.8 | 1.02 | 13.3 | 1.03 | 1.38 | 12.7 |
| 7 | 4.28 | 14.5 | 0.961 | 48.7 | 33.8 | 14.2 | 24.3 | 16.8 | 1.02 | 13.3 | 1.19 | 1.38 | 12.7 |
| 8 | 4.23 | 14.5 | 0.961 | 53.2 | 33.8 | 14.2 | 24.3 | 16.8 | 1.02 | 10.8 | 1.11 | 1.38 | 12.7 |
| 9 | 4.20 | 14.5 | 0.961 | 48.7 | 33.8 | 12.4 | 24.3 | 16.8 | 1.02 | 10.8 | 1.11 | 1.38 | 12.7 |
| 10 | 4.19 | 14.5 | 0.961 | 48.7 | 30.3 | 14.2 | 24.3 | 16.8 | 1.02 | 10.8 | 1.11 | 1.38 | 12.7 |
