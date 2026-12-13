# Benchmark

Scenarios the tuner never sees; effects on, camera as calibrated. A race ends at the first off-track. *Lapped*: share of races that complete at least one lap.

## random (20 races)

| Parameters | Lapped | Mean laps | Best lap (s) | LOST | Mean abs offset |
|---|---|---|---|---|---|
| defaults | 95% | 4.05 | 13.4 | 0% | 0.18 |
| tuned.json | 100% | 6.20 | 9.0 | 0% | 0.28 |

## dark_mat (10 races)

| Parameters | Lapped | Mean laps | Best lap (s) | LOST | Mean abs offset |
|---|---|---|---|---|---|
| defaults | 90% | 1.12 | 49.1 | 1% | 0.15 |
| tuned.json | 80% | 1.24 | 34.9 | 1% | 0.22 |

## white_board (10 races)

| Parameters | Lapped | Mean laps | Best lap (s) | LOST | Mean abs offset |
|---|---|---|---|---|---|
| defaults | 100% | 3.17 | 18.7 | 0% | 0.24 |
| tuned.json | 100% | 4.74 | 12.4 | 0% | 0.27 |

## Reference videos (share of frames)

| Video | Parameters | BOTH_EDGES + DASHES | LOST |
|---|---|---|---|
| `2026110811243200.mp4` | defaults | 40% | 8% |
| `2026110811243200.mp4` | tuned.json | 52% | 8% |
| `2026110811251900.mp4` | defaults | 54% | 7% |
| `2026110811251900.mp4` | tuned.json | 51% | 7% |
| `2026110811270800.mp4` | defaults | 62% | 5% |
| `2026110811270800.mp4` | tuned.json | 49% | 5% |
| `4.mp4` | defaults | 60% | 0% |
| `4.mp4` | tuned.json | 52% | 0% |
