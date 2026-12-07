# Simulator: tuner and benchmark

Date: 2026-12-07
Status: approved in conversation
Issue: #15
Builds on: [2026-12-06-simulator-design.md](2026-12-06-simulator-design.md), section
"Headless mode, training and benchmark". Where this document is more specific, it wins.

## Intent

Find driver parameters that do better on tracks the driver has never seen than the
hand-set defaults, and show it with a fixed benchmark. The race track is unknown, so the
tuner trains on random A0 tracks only; the dark mat and the white board are kept for the
benchmark (#10 and the narrow random tracks of #9 are measured there).

## Goals, non-goals, anti-goals

- **Goals:** `python tune.py` writes tuned parameters and a short report in about two hours
  on the development laptop (16 cores); `python benchmark.py` compares parameter files on
  scenarios the tuner never saw, in the simulator and on the reference videos.
- **Non-goals:** changing the driver's algorithms, tuning on the traced tracks, a GUI.
- **Anti-goals:** a tuned file that wins in the simulator but is worse on the reference
  videos; defaults that change without the user deciding (the tuner only writes a file).

## Approaches

- **Random search, then a local refinement (chosen, as in the simulator design).** Simple,
  no new dependencies, every candidate judged on the same scenarios.
- Bayesian optimisation or CMA-ES: fewer candidates for the same result, but a new
  dependency or much more code, and the score is noisy across scenarios. Not now.

## Design

- **Search space** (`params/search_space.json`, a JSON object `{name: [low, high]}`):
  steering look-ahead, the speeds of the speed table (`speed_table.<i>`, the speed of row
  i), the confidence caps, speed rise per frame, and the turn memory threshold, length and
  ramp. Integers stay integers; values outside a range are never tried.
- **Scenarios** (Claude's call): 16, one per core. Scenario k is random track
  `random:<1000 + k>` with race seed k, the realism effects on, and the camera different from
  the driver's calibration on purpose: height ±10 %, focal length ±5 %, horizon ±3 px, drawn
  from a fixed seed. The same 16 scenarios for every candidate, so candidates are compared on
  identical conditions.
- **Score:** the mean over the scenarios of the laps driven, with the fraction of the lap in
  progress, under the headless rule (a race ends at the first off-track). Leaving the track
  costs the rest of that race, so safety is part of the score.
- **Search:** with a budget of B candidates (default 200): the defaults first, then
  random candidates until 3/4 of the budget, then a refinement around the best: each
  parameter in turn is moved up and down by 10 % of its range, a move is kept if the score
  improves, and the step halves when a full round brings nothing. Races run in parallel
  processes.
- **Output:** the best parameters via `driver.params.save_params` (default
  `params/tuned.json`) and a Markdown report next to it (`params/tuned_report.md`): the
  score of the defaults and the best, the best values, and the ten best candidates.
- **Benchmark** (`python benchmark.py --params A.json [B.json ...]`, the defaults are
  always included): random tracks `random:2000` ... `random:2019` (race seed 0), the dark mat
  and the white board with seeds 0-9 each, the realism effects on and the camera as
  calibrated. A table per scenario group: share of races that complete a lap, mean laps,
  mean best lap, share of `LOST` frames, mean `|center_offset|`. With `--videos DIR`, also
  the confidence shares on the reference videos in that folder (`LOST` must not be higher,
  `BOTH_EDGES` + `DASHES` not lower). The table is printed and saved as Markdown
  (`--out`, default next to the first parameters file).

## Left to the builder

The exact parameter ranges (wide, but each must keep the driver sane), the report layout,
and how progress is shown while tuning.
