# How many location bits match a second receive-beam probe?

This repository replays public DeepSense 6G roadside measurements. A vehicle sends a fixed-length road-segment ID. A receiver with the same map probes the assigned beam. The primary radio comparator uses zero location bits, probes the same two training-selected beams on each target, and keeps the stronger measurement. A miss is a power loss **greater than 3 dB** relative to the strongest of 64 beams in that sweep. All policies use the same eligible targets.

## Findings

| One probe with two GPS bits vs. two fixed radio probes | Test sweeps | Equal-frequency GPS misses | Learned GPS misses | Fixed radio misses |
|---|---:|---:|---:|---:|
| Scenario 2 · same-epoch GPS · 9 released pass groups | 778 | 299 | 323 | 448 |
| Scenario 34 · earlier GPS · 8 passes | 810 | 168 | 162 | 75 |

- **Scenario 2.** One bit first beat fixed radio by observed count (426 and 427 misses). Two bits first met the prespecified rule for both encoders, a simultaneous upper 95% limit at or below zero for GPS minus radio. Both encoders won on all nine held-out passes. Only Scenario 2 retained a match after adjustment across seven recordings. [Pass counts](experiments/location_crossover/results/pass_misses.csv) · [Adjusted results](experiments/location_crossover/familywise_review.csv)
- **Blind Scenario 34.** The first 23 available passes trained the policies. Earlier GPS determined the commands for the last eight before test RF was opened. Learned GPS incurred 87 excess misses, or +10.74 percentage points. The nominal simultaneous pass-bootstrap interval was [+3.74, +17.75] and the conservative conditional interval was [−98.14, +100]. Only two bits were tested. The crossover budget remains unknown. [Blind scores and intervals](experiments/location_crossover/scenario34_results/score/results.json)
- **Tracking and guided probing, retrospective.** With one GPS probe, neither two-bit encoder established adjusted superiority over validation-selected radio across eight recordings. Against Scenario 2’s depth-63 tracker, equal-frequency GPS first qualified at four bits under the common-width band and three under the Bonferroni sensitivity, with either pass grouping. In Scenario 34, spending a second GPS-guided probe repaired 111 of 123 wrong learned choices. Guided GPS missed 51/810 versus 63/810 for tracking (adjusted interval [−6.19, +3.23] percentage points). Tracking had lower mean loss, 0.88 vs. 1.05 dB. [Budget and grouping results](experiments/location_crossover/native_split_sensitivity/results/crossovers.csv) · [Guided comparisons](experiments/location_crossover/guided_probes/results/inference/contrasts.csv) · [Loss distributions](experiments/location_crossover/loss_distributions/results/)
- **Finite-cohort minima, post hoc.** A fixed decoder with one bit and one probe can command at most two beams. Probing both covers every success of that decoder. Both frozen two-bit encoders beat all 2,016 fixed pairs on each of Scenarios 2, 5, 6 and 8, establishing an exact two-bit minimum on those sweeps. With **two** guided probes in Scenario 8, one bit identified the unordered pair and reproduced all 907 equal-frequency powers, with 251 misses versus 364 for the best fixed pair in hindsight. Only Scenario 8 showed adjusted guided superiority, against fixed radio. [All pairs](experiments/location_crossover/all_pairs_review.csv) · [One-bit recoding](experiments/location_crossover/guided_probes/scenario8_recoding.json)

Scenarios 2 and 8 each shared a receiver location with a design recording. The nominal bootstrap conditions on fitted policies and resamples held-out passes within a recording. With few passes it can undercover. The conservative interval assumes independent passes and conditions on committed commands. Probe counts and relative power loss were measured. A deployment claim about time saved would also require message delivery, switching and dwell times.

## Verify the archive offline

Run from the checkout root on Linux or a POSIX system with Python 3.11. The reference run used Linux, Python 3.11.18 and NumPy 2.2.6. Only installation requires network access.

```sh
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -m experiments.location_crossover.reproduce
```

The verifier checks original code, policy and action digests, reconstructs the two primary comparisons, and regenerates the seven-recording adjustment, guided intervals and power-loss tables. It also repeats the Scenario 8 recoding and the retrospective Scenario 34 history-versus-beam-40 check (61 vs. 62 misses on 267 sweeps). It uses temporary outputs and exits with an error on disagreement. For the primary counts and both blind interval families as JSON, run `python -m experiments.location_crossover.verify_archive`.

## Replay from public measurements

1. Obtain the position and beam-power release at the pinned revision. The optional neural replay also uses the model source from this checkout. [Position-aided prediction study](https://doi.org/10.1109/ICC45041.2023.10278998) · [Upstream code and license notice](https://github.com/jmoraispk/Position-Beam-Prediction/tree/a95188eb527b94cc93d83e0b56d0f8cc27ae4dbf#license-and-referencing)

   ```sh
   mkdir -p data
   git clone https://github.com/jmoraispk/Position-Beam-Prediction.git data/position-release
   git -C data/position-release checkout --detach a95188eb527b94cc93d83e0b56d0f8cc27ae4dbf
   ```

2. Save **version 1** of the native Scenario 2 ZIP as `data/scenario2.zip`, preserving its original bytes. It supplies the pass-boundary, coordinate, clock and beam-index audits. [Scenario 2 ZIP](https://www.kaggle.com/datasets/haythemkrid/deepsense6g-scenario-02/versions/1)
3. Put the challenge index at `data/native/ml_challenge_dev_radar_pos.csv`. From the native ZIP, copy `scenario34_new/scenario34/scenario34.csv` to `data/native/34/scenario34/scenario34_dev.csv`. Copy the native `unit2/GPS_data/` and `unit1/mmWave_data/` directories beside that manifest, preserving their names. The replay verifies the manifests against the archived digests. The original fit and score receipts document the checked mirror files. The optional GPS mirror downloader uses the Python `requests` package. [DeepSense challenge](https://www.deepsense6g.net/challenge2022/) · [Challenge index mirror](https://www.kaggle.com/datasets/shaimaahassanen/bf-radar) · [Native Scenario 34](https://www.kaggle.com/datasets/haythemkrid/deepsense6g-scenario-34) · [Source receipts](experiments/location_crossover/scenario34_results/)

With these inputs in place, run the NumPy replays from the repository root. All three paths may point to existing downloads.

```sh
python -m experiments.location_crossover.reproduce --measurements \
  data/position-release/Gathered_data_DEV data/native data/scenario2.zip
```

This refits the primary encoders, registers and freezes Scenario 34 before scoring, and compares the generated scientific records with the archive. It also runs the eight-recording tracking, radio-selection, guided-pair and exhaustive fixed-pair comparisons, GPS calibration and fix-lag checks, and the few-pass coverage simulation. The blind replay generates fresh receipt times and hashes that link them. Commands, pass and sweep outcomes, and the stored interval values must reproduce. The registered protocol is retained at its original path because the freeze authenticates its exact bytes. The freeze records document the local order of operations. They have no independent public timestamp.

To refit just the primary seven-recording comparison, use the pinned position release alone.

```sh
python -m experiments.location_crossover.run \
  --data data/position-release/Gathered_data_DEV --output runs/within-recording
diff -r experiments/location_crossover/results runs/within-recording
```

The full-coordinate neural comparison uses a separate CPU environment. Its pinned versions reproduce the archived fits on the reference Linux system.

```sh
python3.11 -m venv runs/neural-env
runs/neural-env/bin/python -m pip install numpy==1.26.4
runs/neural-env/bin/python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.0.1+cpu
runs/neural-env/bin/python -m experiments.location_crossover.full_gps \
  --repo data/position-release --output runs/full-gps
diff -r experiments/location_crossover/full_gps_results runs/full-gps
```

The values in Figure 1 come from the Scenario 2 rows of the [fixed-pair budget results](experiments/location_crossover/results/risk_by_budget.csv) and the [adjusted tracker contrasts](experiments/location_crossover/budget_radio/results/contrasts.csv). To render Figure 2, install Matplotlib 3.11.2 in a plotting environment and run `python -m experiments.location_crossover.loss_distributions.plot --output runs/frozen_policy_loss.pdf`.

## Repository map

| Content | Files |
|---|---|
| Encoder implementations, chronological split and decision rule | [Baselines](baselines/) · [Primary protocol](experiments/location_crossover/protocol.json) · [Fitted maps and results](experiments/location_crossover/results/) |
| Original blind commitment and evaluated sweeps | [Registered protocol](experiments/location_crossover/scenario34_plan.md) · [Registration](experiments/location_crossover/scenario34_results/registration.json) · [Freeze](experiments/location_crossover/scenario34_results/freeze.json) · [814 commands](experiments/location_crossover/scenario34_results/actions.csv) · [810 scored targets](experiments/location_crossover/scenario34_results/score/target_outcomes.csv) |
| Radio tracker, selection folds and fixed GPS budgets | [Tracker settings, per-pass and per-sweep results](experiments/location_crossover/acquisition_tracking/results/) · [Radio selection](experiments/location_crossover/radio_selection/results/) · [Zero through four bits](experiments/location_crossover/budget_radio/results/) |
| Second guided probe and continuous loss | [Frozen pairs and common target IDs](experiments/location_crossover/guided_probes/results/) · [Mean and tail losses](experiments/location_crossover/loss_distributions/results/) · [Loss-figure code](experiments/location_crossover/loss_distributions/plot.py) |
| GPS input checks and retrospective subgroups | [Calibration](experiments/location_crossover/calibration_control/results/) · [Scenario 2 fix lag](experiments/location_crossover/recorded_gps_lag/results/) · [Scenario 34 paired earlier fixes](experiments/location_crossover/acquisition_tracking/results/score/lag_summary.json) · [History control](experiments/location_crossover/scenario34_history_holdout/results/reviewer_checks.json) |
| Endpoint selectivity, few-pass coverage and independent-session inventory | [Endpoint and clock checks](experiments/location_crossover/followup_diagnostics/results/) · [Coverage simulation](experiments/location_crossover/scenario34_coverage_review.json) · [GPS-only session audit](experiments/location_crossover/session_feasibility/inventory.json) |

The archive contains derived results and the original freeze records. Obtain raw measurements under the respective providers’ access terms. Please cite the original measurement and position-prediction releases when using the data. [DeepSense dataset paper](https://doi.org/10.1109/MCOM.006.2200730) · [DeepSense citation guidance](https://deepsense6g.net/citations/) · [Position release](https://github.com/jmoraispk/Position-Beam-Prediction)
