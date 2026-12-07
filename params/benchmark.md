# Benchmark

Scenarios the tuner never sees; effects on, camera as calibrated. A race ends at the first off-track. *Lapped*: share of races that complete at least one lap.

## random (20 races)

| Parameters | Lapped | Mean laps | Best lap (s) | LOST | Mean abs offset |
|---|---|---|---|---|---|
| defaults | 85% | 5.55 | 7.7 | 2% | 0.25 |
| tuned.json | 80% | 5.63 | 7.5 | 2% | 0.19 |

## dark_mat (10 races)

| Parameters | Lapped | Mean laps | Best lap (s) | LOST | Mean abs offset |
|---|---|---|---|---|---|
| defaults | 100% | 1.75 | 30.9 | 0% | 0.18 |
| tuned.json | 100% | 1.70 | 33.4 | 0% | 0.14 |

## white_board (10 races)

| Parameters | Lapped | Mean laps | Best lap (s) | LOST | Mean abs offset |
|---|---|---|---|---|---|
| defaults | 70% | 1.03 | 11.8 | 0% | 0.18 |
| tuned.json | 10% | 0.64 | 13.2 | 0% | 0.15 |

## Reference videos (share of frames)

| Video | Parameters | BOTH_EDGES + DASHES | LOST |
|---|---|---|---|
| `2026110811243200.mp4` | defaults | 59% | 11% |
| `2026110811243200.mp4` | tuned.json | 56% | 11% |
| `2026110811251900.mp4` | defaults | 55% | 11% |
| `2026110811251900.mp4` | tuned.json | 54% | 11% |
| `2026110811270800.mp4` | defaults | 60% | 10% |
| `2026110811270800.mp4` | tuned.json | 58% | 10% |
| `4.mp4` | defaults | 58% | 0% |
| `4.mp4` | tuned.json | 61% | 0% |
